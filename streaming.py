from __future__ import annotations

import json, time, os
from queue import Queue
from threading import Thread
from typing import Any, Callable, Iterable, Mapping

from openai import OpenAI

from .planner import PlannerEnvironment, PlannerContext
from .planner.context import ContextAssembler
from . import chatlog
import utils

environment = PlannerEnvironment()
environment.register_defaults()

client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))

break_streaming = False

def stream_events(input_text, past_messages, log_filename, history_text="",
                  custom_system=None, custom_model=None, on_stream_end=None, user_id=None):
    global break_streaming
    break_streaming = False
    print(input_text)

    if custom_model:
        messages = create_chat(input_text, past_messages, history_text="", custom_system=custom_system)
        
        max_completion_tokens = 3000
        if custom_model == 'cheap':
            model = 'gpt-5-nano'
        elif custom_model == "gpt-5.6-terra-long":
            model = "gpt-5.6-terra"
            max_completion_tokens = 28000
        elif custom_model:
            model = custom_model
            
        utils.fillin_training_end(messages, model)

        messages, context_info = environment.direct_context.prepare_messages(
            messages,
            conversation_id=log_filename,
            user_id=user_id,
            history_text=history_text,
            max_tokens=max_completion_tokens,
        )

        print(model)
        completion = client.chat.completions.create(model=model, messages=messages,
                                                    stream=True, max_completion_tokens=max_completion_tokens,
                                                    temperature=1, verbosity="medium")

        response = ""
        def process_chunk(line):
            nonlocal response
            if line.choices[0].delta.content:
                token = line.choices[0].delta.content
                response += token
                return token

        for event in CompletionEventStream(map(process_chunk, completion)):
            yield event
            if break_streaming:
                break
    else:
        messages = create_chat(input_text, past_messages, custom_system=custom_system)

        planner = environment.planner(conversation_id=log_filename)

        def source(progress_sink):
            planner_context = PlannerContext(
                user_id_for_memory=user_id,
                history_list_raw_data=history_text,
                current_timestamp=time.time(),
                metadata={
                    "progress_sink": progress_sink,
                    "model_policy": {
                        "selection_profile": "quality_first",
                        "min_quality": 0.7,
                    }
                }
            )

            response_stream = planner.stream_response(
                messages,
                max_tokens=10000,
                context=planner_context,
            )

            progress_sink(
                phase="initialize",
                message=str(response_stream.id)
            )

            progress_sink(
                phase="streaming",
                message=f"Streaming response from {response_stream.model}…",
            )

            print(planner.current_plan_text())

            return response_stream

        ces = CompletionEventStream(source)
        for event in ces:
            yield event
            if break_streaming:
                break

        response = ces.response

        print(planner.explain(ces.streamresponse.id))

    messages.append({"role": "assistant", "content": response})
    
    ## Write all out to logs
    if log_filename:
        if user_id:
            chatlog.save_log(os.path.join("logs", log_filename), [{"role": "memory", "content": user_id}] + messages)
        else:
            chatlog.save_log(os.path.join("logs", log_filename), messages)

    if on_stream_end:
        on_stream_end(response)

def stream_text(input_text, past_messages, log_filename, history_text="",
                custom_system=None, custom_model=None, on_stream_end=None, user_id=None):
    global break_streaming
    break_streaming = False
    print(input_text)

    messages = create_chat(input_text, past_messages, history_text=history_text, custom_system=custom_system)

    max_completion_tokens = 3000
    if custom_model == 'cheap':
        model = 'gpt-5-nano'
    elif custom_model == "gpt-5.6-terra-long":
        model = "gpt-5.6-terra"
        max_completion_tokens = 28000
    elif custom_model:
        model = custom_model
    else:
        model = "gpt-5.6-terra"
            
    utils.fillin_training_end(messages, model)
    print(model)
    completion = client.chat.completions.create(model=model, messages=messages,
                                                stream=True, max_completion_tokens=max_completion_tokens,
                                                temperature=1, verbosity="medium")

    response = ""
    for line in completion:
        if line.choices[0].delta.content:
            token = line.choices[0].delta.content
            print(token, end="")
            response += token
            if break_streaming:
                break
            yield token

    messages.append({"role": "assistant", "content": response})
    
    ## Write all out to logs
    if log_filename:
        if user_id:
            chatlog.save_log(os.path.join("logs", log_filename), [{"role": "memory", "content": user_id}] + messages)
        else:
            chatlog.save_log(os.path.join("logs", log_filename), messages)

    if on_stream_end:
        on_stream_end(response)


def create_chat(input_text, past_messages, history_text="", custom_system=None):
    if custom_system:
        system_message = custom_system
    else:
        system_message = utils.get_default_system_message()

    print(history_text)

    if history_text:
        system_message += "\n\n" + history_text

    system_message += "\n\n" + utils.get_default_response_policy()
    
    messages = [{"role": "system", "content": system_message}]

    if past_messages:
        for message in past_messages:
            messages.append(message)
    messages.append({"role": "user", "content": input_text})

    return messages

Event = Mapping[str, Any]
ProgressSink = Callable[..., None]
ChunkSource = Iterable[str] | Callable[[ProgressSink], Iterable[str]]


class CompletionEventStream:
    """
    Wrap text chunks as Server-Sent Events.

    Emits:
      event: status
      event: delta
      event: done
      event: error

    `source` can be either:
      - an iterable of text chunks
      - a factory: progress_sink -> iterable of text chunks
    """

    def __init__(
        self,
        source: ChunkSource,
        *,
        done_payload: Mapping[str, Any] | None = None,
    ) -> None:
        self.source = source
        self.done_payload = dict(done_payload or {})
        self._queue: Queue[Event | None] = Queue()
        self.response = ""
        self.streamresponse = None

    def progress_sink(
        self,
        event: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        payload = {**dict(event or {}), **kwargs}
        payload.setdefault("type", "status")
        self._queue.put(payload)

    def emit_delta(self, text: str) -> None:
        self.response += text
        self._queue.put({
            "type": "delta",
            "text": text,
        })

    def close(self) -> None:
        self._queue.put(None)

    def __iter__(self):
        Thread(target=self._run, daemon=True).start()

        while True:
            event = self._queue.get()
            if event is None:
                break
            yield self._format_sse(event)

    def _run(self) -> None:
        try:
            self.progress_sink(
                phase="started",
                message="Thinking…",
            )

            if callable(self.source):
                self.streamresponse = self.source(self.progress_sink)
                iterator = self.streamresponse.chunks
            else:
                iterator = self.source

            for chunk in iterator:
                if chunk:
                    self.emit_delta(chunk)
                    
            self._queue.put({
                "type": "done",
                **self.done_payload,
            })

        except Exception as exc:
            print(exc)
            self._queue.put({
                "type": "error",
                "message": f"{type(exc).__name__}: {exc}",
            })
        finally:
            self.close()

    @staticmethod
    def _format_sse(event: Event) -> str:
        return json.dumps(event, ensure_ascii=False, default=str) + "\n"

