import os
import json
from dotenv import load_dotenv
from typing import Any

# Load workspace env relative to the script directory
script_dir = os.path.dirname(os.path.abspath(__file__))
env_path = os.path.abspath(os.path.join(script_dir, "..", "..", ".env"))
load_dotenv(env_path)

from google.adk.agents.run_config import RunConfig, StreamingMode
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from expense_agent.agent import root_agent

def main():
    dataset_path = os.path.join(script_dir, "datasets", "basic-dataset.json")
    output_path = os.path.join(script_dir, "..", "..", "artifacts", "traces", "generated_traces.json")

    with open(dataset_path, "r") as f:
        dataset = json.load(f)

    eval_cases = []

    for case in dataset["eval_cases"]:
        case_id = case["eval_case_id"]
        print(f"\nRunning case: {case_id}...")

        # Initialize fresh runner and session service
        session_service = InMemorySessionService()
        session = session_service.create_session_sync(user_id="eval_user", app_name="expense_agent")
        runner = Runner(agent=root_agent, session_service=session_service, app_name="expense_agent")

        # Parse the prompt payload
        prompt_text = case["prompt"]["parts"][0]["text"]
        payload = json.loads(prompt_text)

        message = types.Content(
            role="user",
            parts=[types.Part.from_text(text=json.dumps(payload))]
        )

        # Run first turn
        events = list(runner.run(
            new_message=message,
            user_id="eval_user",
            session_id=session.id,
            run_config=RunConfig(streaming_mode=StreamingMode.SSE),
        ))

        # Check if paused for human approval
        paused = False
        for event in events:
            if event.long_running_tool_ids and "approval" in event.long_running_tool_ids:
                paused = True
                break

        if paused:
            # Get the security event flag from the session state
            updated_session = session_service.get_session_sync(
                app_name="expense_agent", user_id="eval_user", session_id=session.id
            )
            is_security_event = updated_session.state.get("security_event", False)
            
            # Automate decision: approved for clean requests, rejected for prompt injections
            decision = "rejected" if is_security_event else "approved"
            print(f"  PAUSED: security_event={is_security_event}. Automated decision={decision}.")

            resume_message = types.Content(
                role="user",
                parts=[
                    types.Part(
                        function_response=types.FunctionResponse(
                            id="approval",
                            name="approval",
                            response={"approval": decision}
                        )
                    )
                ]
            )
            list(runner.run(
                new_message=resume_message,
                user_id="eval_user",
                session_id=session.id,
                run_config=RunConfig(streaming_mode=StreamingMode.SSE),
            ))

        # Fetch final session state
        final_session = session_service.get_session_sync(
            app_name="expense_agent", user_id="eval_user", session_id=session.id
        )

        # Convert events to turns
        turns = []
        current_turn = None
        turn_index = 0

        for ev in final_session.events:
            is_user_turn_start = (ev.content and ev.content.role == "user")
            
            if is_user_turn_start:
                if current_turn is not None:
                    turns.append(current_turn)
                current_turn = {
                    "turn_index": turn_index,
                    "events": []
                }
                turn_index += 1

            if current_turn is not None:
                if ev.author == "user":
                    author = "user"
                elif ev.author == "tool":
                    author = "tool"
                else:
                    if ev.node_info and ev.node_info.name == "risk_reviewer":
                        author = "risk_reviewer"
                    else:
                        author = "expense_agent"

                if ev.content:
                    content_dict = ev.content.model_dump(mode="json", exclude_none=True)
                elif ev.output:
                    content_dict = {
                        "role": "model",
                        "parts": [{"text": f"Node {ev.node_info.name if ev.node_info else ''} output: {json.dumps(ev.output)}"}]
                    }
                else:
                    continue

                current_turn["events"].append({
                    "author": author,
                    "content": content_dict
                })

        if current_turn is not None:
            turns.append(current_turn)

        # Find the final model response content for candidate responses validation
        final_response_content = None
        for turn in reversed(turns):
            for ev in reversed(turn["events"]):
                if ev["author"] != "user" and ev.get("content"):
                    parts = ev["content"].get("parts", [])
                    if any(p.get("text") for p in parts):
                        final_response_content = ev["content"]
                        break
            if final_response_content:
                break
        
        if not final_response_content:
            final_response_content = {
                "role": "model",
                "parts": [{"text": "Workflow completed."}]
            }

        # Build EvalCase matching Shape B (complete trace)
        eval_case = {
            "eval_case_id": case_id,
            "responses": [
                {
                    "response": final_response_content
                }
            ],
            "agent_data": {
                "agents": {
                    "expense_agent": {
                        "agent_id": "expense_agent",
                        "instruction": "Main expense approval workflow agent"
                    },
                    "risk_reviewer": {
                        "agent_id": "risk_reviewer",
                        "instruction": "Expert expense risk reviewer"
                    }
                },
                "turns": turns
            }
        }
        eval_cases.append(eval_case)

    # Save to generated_traces.json
    output_data = {"eval_cases": eval_cases}
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output_data, f, indent=2)
    print(f"\nSuccessfully generated traces for {len(eval_cases)} cases at {output_path}")

if __name__ == "__main__":
    main()
