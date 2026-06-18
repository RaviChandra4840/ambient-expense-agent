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
import os
import json
import logging
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

from fastapi import FastAPI, HTTPException, Request
from google.adk.cli.fast_api import get_fast_api_app
from google.adk.runners import Runner
from google.adk.sessions.sqlite_session_service import SqliteSessionService
from google.genai import types

from expense_agent.app_utils.telemetry import setup_telemetry
from expense_agent.app_utils.typing import Feedback
from expense_agent.agent import root_agent

# Configure standard Python logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)

# Telemetry setup
setup_telemetry()

allow_origins = (
    os.getenv("ALLOW_ORIGINS", "").split(",") if os.getenv("ALLOW_ORIGINS") else None
)

# Artifact bucket for ADK (passed via env var)
logs_bucket_name = os.environ.get("LOGS_BUCKET_NAME")
artifact_service_uri = f"gs://{logs_bucket_name}" if logs_bucket_name else None

AGENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
session_service_uri = None

# Initialize the default ADK FastAPI application
app: FastAPI = get_fast_api_app(
    agents_dir=AGENT_DIR,
    web=True,
    artifact_service_uri=artifact_service_uri,
    allow_origins=allow_origins,
    session_service_uri=session_service_uri,
    otel_to_cloud=False,  # Telemetry: Set otel_to_cloud=False
)
app.title = "ambient-expense-agent"
app.description = "API for interacting with the Agent ambient-expense-agent"

# Persistent session database path (shared with ADK server)
db_path = os.path.join(AGENT_DIR, "expense_agent", ".adk", "session.db")
os.makedirs(os.path.dirname(db_path), exist_ok=True)
session_service = SqliteSessionService(db_path)

# ADK workflow runner
runner = Runner(
    agent=root_agent,
    session_service=session_service,
    app_name="expense_agent"
)


@app.post("/feedback")
def collect_feedback(feedback: Feedback) -> dict[str, str]:
    """Collect and log feedback."""
    logger.info(f"Feedback received: {feedback.model_dump()}")
    return {"status": "success"}


@app.post("/")
@app.post("/pubsub")
async def handle_pubsub(request: Request):
    """Ambient endpoint to receive Pub/Sub messages and drive the workflow."""
    try:
        payload = await request.json()
    except Exception as e:
        logger.error(f"Failed to parse JSON payload: {e}")
        raise HTTPException(status_code=400, detail="Invalid JSON payload")

    logger.info(f"Received Pub/Sub message payload: {payload}")

    # 1. Normalize the subscription path to keep session records readable
    # E.g. "projects/my-project/subscriptions/my-subscription" -> "my-subscription"
    subscription = payload.get("subscription")
    if subscription:
        user_id = subscription.split("/")[-1]
    else:
        user_id = "default-sub"

    # 2. Extract message data and messageId
    message_data = payload.get("message", {})
    message_id = message_data.get("messageId")
    if not message_id:
        import uuid
        message_id = str(uuid.uuid4())

    session_id = message_id

    # 3. Extract the Pub/Sub payload data (which can be base64-encoded or raw JSON)
    raw_data = message_data.get("data")
    if raw_data:
        # Wrap as {"data": raw_data} so the workflow's parse_event node base64 decodes it
        workflow_input = {"data": raw_data}
    else:
        # Direct JSON fallback (e.g. for local testing or manual trigger payloads)
        workflow_input = message_data.get("attributes") or message_data or payload

    logger.info(f"Starting workflow run for user_id={user_id}, session_id={session_id}")

    # 4. Create session in database if it does not exist
    session = await session_service.get_session(
        app_name="expense_agent",
        user_id=user_id,
        session_id=session_id
    )
    if not session:
        session = await session_service.create_session(
            app_name="expense_agent",
            user_id=user_id,
            session_id=session_id
        )

    # 5. Execute workflow using the Runner
    message_content = types.Content(
        role="user",
        parts=[types.Part.from_text(text=json.dumps(workflow_input))]
    )

    events = []
    try:
        async for event in runner.run_async(
            user_id=user_id,
            session_id=session_id,
            new_message=message_content,
        ):
            events.append(event)
    except Exception as e:
        logger.exception(f"Error running workflow: {e}")
        raise HTTPException(status_code=500, detail=f"Workflow execution failed: {str(e)}")

    # 6. Check if workflow is paused (Human-in-the-loop) or completed
    paused = False
    interrupt_msg = None
    for event in events:
        if event.long_running_tool_ids and "approval" in event.long_running_tool_ids:
            paused = True
            if event.content and event.content.parts:
                for part in event.content.parts:
                    if part.function_call and part.function_call.name == "approval":
                        interrupt_msg = part.function_call.args.get("message")

    if paused:
        logger.info(f"Workflow paused waiting for manual approval. user_id={user_id}, session_id={session_id}")
        return {
            "status": "paused",
            "session_id": session_id,
            "user_id": user_id,
            "message": interrupt_msg or "Manual approval required"
        }
    else:
        # Load the updated session state to get the final outcome
        updated_session = await session_service.get_session(
            app_name="expense_agent",
            user_id=user_id,
            session_id=session_id
        )
        final_status = "unknown"
        if updated_session:
            final_status = updated_session.state.get("final_status", "unknown")

        logger.info(f"Workflow completed. final_status={final_status}, user_id={user_id}, session_id={session_id}")
        return {
            "status": "completed",
            "session_id": session_id,
            "user_id": user_id,
            "final_status": final_status
        }


# Main execution
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8585)
