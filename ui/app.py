"""Minimal web page. All answering happens in the API; this only displays its replies."""

import json
import os

import httpx
import streamlit as st

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")


def ask(question: str, area) -> tuple[dict | None, str]:
    """Show the answer in `area` as it arrives. Return (complete reply, error message)."""
    text = ""
    try:
        with httpx.stream(
            "POST", f"{API_URL}/ask/stream", json={"question": question}, timeout=60
        ) as response:
            if response.status_code != 200:
                response.read()
                return None, response.json()["error"]["message"]
            for line in response.iter_lines():
                event = json.loads(line)
                if event["type"] == "done":
                    return event, ""
                if event["type"] == "error":
                    return None, event["message"]
                text = text + event["text"] if event["type"] == "text" else ""
                area.markdown(text)
    except httpx.TimeoutException:
        return None, "The API took too long to reply. Please try again."
    except httpx.TransportError:
        return None, "Cannot reach the API. Is it running?"
    except (ValueError, KeyError, TypeError):
        pass
    return None, "The API sent an unexpected reply."


st.set_page_config(page_title="Kubernetes docs Q&A")
st.title("Kubernetes docs Q&A")
st.write("Answers come only from the indexed Kubernetes documentation pages.")

with st.form("question"):
    question = st.text_input("Your question", max_chars=1000)
    submitted = st.form_submit_button("Ask")

if submitted:
    area = st.empty()
    area.caption("Searching the documentation...")
    reply, problem = ask(question, area)
    if problem:
        area.error(problem)
    elif reply["refused"]:
        area.warning(f"**Question refused.** {reply['answer']}")
    else:
        area.markdown(reply["answer"])
        st.subheader("Sources")
        for source in reply["sources"]:
            name = " > ".join(filter(None, [source["title"], source["section"]]))
            st.markdown(f"- [{name}]({source['url']})")
