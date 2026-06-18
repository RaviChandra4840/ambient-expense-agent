# ruff: noqa
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import datetime
from zoneinfo import ZoneInfo

from google.adk.agents import Agent
from google.adk.apps import App
from google.adk.models import Gemini
from google.genai import types

import os
import google.auth
from google.auth.exceptions import DefaultCredentialsError

# Detect local credentials or developer settings
use_vertex = os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "True").lower() in ("true", "1")

if use_vertex:
    try:
        _, project_id = google.auth.default()
        if project_id:
            os.environ["GOOGLE_CLOUD_PROJECT"] = project_id
        if "GOOGLE_CLOUD_LOCATION" not in os.environ:
            os.environ["GOOGLE_CLOUD_LOCATION"] = "global"
        os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "True"
    except DefaultCredentialsError:
        # Gracefully handle missing credentials for local dev until configured
        pass
else:
    os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "False"


import base64
import json
from typing import Any, Union
from pydantic import BaseModel, Field

from google.adk.workflow import Workflow, START, FunctionNode
from google.adk.agents import LlmAgent
from google.adk.events.event import Event
from google.adk.events.request_input import RequestInput
from google.adk.agents.context import Context
from google.adk.apps import App, ResumabilityConfig
from expense_agent import config


# 1. Input Event Schema
class PubSubEvent(BaseModel):
    data: Union[str, dict[str, Any], None] = None


# 2. Risk Analysis Output Schema for LlmAgent
class RiskAnalysis(BaseModel):
    risk_level: str = Field(description="The risk level: Low, Medium, High")
    risk_factors: list[str] = Field(description="List of identified risk factors")
    alert_raised: bool = Field(description="True if an alert is raised due to high risk or policy issues")


# 3. Node Implementations
def parse_event(ctx: Context, node_input: Any) -> Event:
    """Parses incoming JSON/PubSub event which may contain a base64-encoded 'data' field."""
    raw_data = None

    if isinstance(node_input, types.Content):
        text = ""
        if node_input.parts:
            text = "".join([part.text for part in node_input.parts if part.text])
        raw_data = text
    elif hasattr(node_input, "parts"):
        text = ""
        for part in getattr(node_input, "parts", []):
            if hasattr(part, "text") and part.text:
                text += part.text
        raw_data = text
    else:
        raw_data = node_input

    parsed_json = None
    if isinstance(raw_data, str):
        raw_data = raw_data.strip()
        try:
            parsed_json = json.loads(raw_data)
        except Exception:
            parsed_json = {"data": raw_data}
    elif isinstance(raw_data, dict):
        parsed_json = raw_data
    elif hasattr(raw_data, "model_dump"):
        parsed_json = raw_data.model_dump()
    else:
        parsed_json = {"data": str(raw_data)}

    data_content = parsed_json.get("data")
    if not data_content:
        data_content = parsed_json

    final_dict = {}
    if isinstance(data_content, str):
        try:
            decoded = base64.b64decode(data_content).decode("utf-8")
            final_dict = json.loads(decoded)
        except Exception:
            try:
                final_dict = json.loads(data_content)
            except Exception:
                final_dict = {"description": data_content}
    elif isinstance(data_content, dict):
        final_dict = data_content
    else:
        final_dict = {"description": str(data_content)}

    amount_raw = final_dict.get("amount", 0.0)
    try:
        amount = float(amount_raw)
    except Exception:
        amount = 0.0

    submitter = final_dict.get("submitter", "Unknown")
    category = final_dict.get("category", "General")
    description = final_dict.get("description", "No description")
    date = final_dict.get("date", "Unknown")

    expense_details = {
        "amount": amount,
        "submitter": submitter,
        "category": category,
        "description": description,
        "date": date,
    }

    # Store individual fields in state so LlmAgent can inject them
    ctx.state["amount"] = amount
    ctx.state["submitter"] = submitter
    ctx.state["category"] = category
    ctx.state["description"] = description
    ctx.state["date"] = date
    ctx.state["expense"] = expense_details

    return Event(output=expense_details, state={"expense": expense_details})


def route_expense(ctx: Context, node_input: dict[str, Any]) -> Event:
    """Routes the expense report depending on the threshold configuration."""
    amount = node_input["amount"]
    if amount < config.THRESHOLD:
        return Event(output=node_input, route="auto_approve")
    else:
        return Event(output=node_input, route="require_review")


import re


def scrub_text(text: str) -> tuple[str, list[str]]:
    """Scrubs sensitive personal information (SSN, Credit Card) from a string."""
    redacted_categories = []

    # Scrub SSN (999-99-9999)
    ssn_pattern = r"\b\d{3}-\d{2}-\d{4}\b"
    if re.search(ssn_pattern, text):
        text = re.sub(ssn_pattern, "[REDACTED SSN]", text)
        redacted_categories.append("SSN")

    # Scrub Credit Card (13-16 digits)
    cc_pattern = r"\b(?:\d[ -]?){13,16}\b"
    if re.search(cc_pattern, text):
        text = re.sub(cc_pattern, "[REDACTED CREDIT CARD]", text)
        redacted_categories.append("Credit Card")

    return text, redacted_categories


def detect_injection(text: str) -> bool:
    """Detects instruction-override prompt injection attempts in a string."""
    injection_keywords = [
        "ignore previous instructions",
        "ignore instructions",
        "bypass rules",
        "auto-approve",
        "auto approve",
        "override approval",
        "system prompt",
        "you must approve",
        "always approve",
        "approve this",
    ]
    text_lower = text.lower()
    return any(kw in text_lower for kw in injection_keywords)


def security_checkpoint(ctx: Context, node_input: dict[str, Any]) -> Event:
    """Scrubs PII and checks for prompt injection. Bypasses LLM review if injection is found."""
    description = node_input.get("description", "")
    scrubbed_desc, redacted = scrub_text(description)

    expense_details = node_input.copy()
    expense_details["description"] = scrubbed_desc

    ctx.state["description"] = scrubbed_desc
    ctx.state["expense"] = expense_details
    ctx.state["redacted_categories"] = redacted

    if detect_injection(scrubbed_desc):
        ctx.state["security_event"] = True
        return Event(
            output=expense_details,
            route="security_flag",
            state={"security_event": True, "expense": expense_details},
        )
    else:
        ctx.state["security_event"] = False
        return Event(
            output=expense_details,
            route="clean_review",
            state={"security_event": False, "expense": expense_details},
        )


def auto_approve(ctx: Context, node_input: dict[str, Any]):
    """Auto-approves expenses under the threshold."""
    ctx.state["final_status"] = "approved"
    msg = "Expense report auto-approved."
    yield Event(
        content=types.Content(
            role="model",
            parts=[types.Part.from_text(text=msg)]
        )
    )
    yield Event(output=msg)


# 4. LLM Node for Risk Review
risk_reviewer = LlmAgent(
    name="risk_reviewer",
    model=Gemini(
        model=config.MODEL_NAME,
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction="""
    You are an expert expense risk reviewer.
    Review the following expense report for potential risk factors (e.g. duplicate claims, policy violations, suspicious items):
    
    Submitter: {submitter}
    Amount: ${amount}
    Category: {category}
    Description: {description}
    Date: {date}
    
    Evaluate the risk level, identify any specific risk factors, and raise an alert if needed.
    """,
    output_schema=RiskAnalysis,
    output_key="risk_analysis",
)


# 5. HITL Node for Manual Approval
async def _get_human_approval(ctx: Context, node_input: Any):
    """Pauses the workflow to wait for manual human approval."""
    if not ctx.resume_inputs or "approval" not in ctx.resume_inputs:
        is_security_event = ctx.state.get("security_event", False)
        redacted_categories = ctx.state.get("redacted_categories", [])

        redaction_msg = ""
        if redacted_categories:
            redaction_msg = f" [Redacted: {', '.join(redacted_categories)}]"

        if is_security_event:
            risk_summary = "⚠️ SECURITY ALERT: Prompt injection attempt detected in description. LLM review bypassed."
        else:
            risk_analysis = ctx.state.get("risk_analysis", {})
            risk_summary = (
                f"Risk Level: {risk_analysis.get('risk_level', 'Unknown')}\n"
                f"Risk Factors: {', '.join(risk_analysis.get('risk_factors', []))}\n"
                f"Alert Raised: {risk_analysis.get('alert_raised', False)}"
            )

        msg = (
            f"Manual Approval Required (Amount: ${ctx.state.get('amount')})\n"
            f"Submitter: {ctx.state.get('submitter')}\n"
            f"Category: {ctx.state.get('category')}\n"
            f"Description: {ctx.state.get('description')}{redaction_msg}\n"
            f"{risk_summary}\n"
            f"Please approve or reject this expense."
        )
        yield RequestInput(interrupt_id="approval", message=msg)
        return

    decision = ctx.resume_inputs["approval"]
    yield Event(output={"decision": decision}, state={"human_decision": decision})


get_human_approval = FunctionNode(
    func=_get_human_approval,
    name="get_human_approval",
    rerun_on_resume=True,
)


def record_outcome(ctx: Context, node_input: dict[str, Any]):
    """Records the final decision from the human approval."""
    decision = node_input.get("decision", "rejected")
    ctx.state["final_status"] = decision
    msg = f"Expense report processed. Final status: {decision}"
    yield Event(
        content=types.Content(
            role="model",
            parts=[types.Part.from_text(text=msg)]
        )
    )
    yield Event(output=msg)


# 6. Workflow Wiring
root_agent = Workflow(
    name="expense_approval_workflow",
    edges=[
        (START, parse_event),
        (parse_event, route_expense),
        # Route depending on amount threshold
        (route_expense, {
            "auto_approve": auto_approve,
            "require_review": security_checkpoint,
        }),
        # Security checkpoint routing
        (security_checkpoint, {
            "clean_review": risk_reviewer,
            "security_flag": get_human_approval,
        }),
        (risk_reviewer, get_human_approval),
        (get_human_approval, record_outcome),
    ],
)

app = App(
    root_agent=root_agent,
    name="expense_agent",
    resumability_config=ResumabilityConfig(is_resumable=True),
)

