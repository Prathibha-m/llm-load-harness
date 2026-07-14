from dataclasses import dataclass


class LLM:
    """Minimal provider contract the load-test harness drives. A provider owns
    its own client, auth, and transport tuning; the harness only ever sees this
    surface, so swapping vendors can't leak provider details into the runner."""

    @dataclass
    class SimpleResponse:
        answer: str
        input_tokens: int
        output_tokens: int
        # Reasoning models bill "thinking" tokens separately from answer tokens;
        # providers without the concept leave this 0. Kept distinct so cost
        # accounting never hides inside output_tokens.
        thinking_tokens: int = 0

    async def complete(
        self, system_prompt: str, question: str, temperature: float
    ) -> "LLM.SimpleResponse":
        """Answer one prompt. Must be a real coroutine (event-loop I/O, not a
        thread-pool shim) — the harness relies on that to drive true concurrency."""
        raise NotImplementedError()

    def parallelism(self) -> int:
        """Provider-recommended max concurrent in-flight requests."""
        raise NotImplementedError()
