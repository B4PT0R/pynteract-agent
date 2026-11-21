import pytest

from pynteract_agent.events import EventBus, TextDelta


def test_event_bus_rejects_transport_payloads():
    events = EventBus()
    seen = []
    events.on("*", seen.append)

    events.emit(TextDelta(text="hello"))

    assert seen == [TextDelta(text="hello")]
    with pytest.raises(TypeError):
        events.emit({"type": "response.output_text.delta", "delta": "raw"})


@pytest.mark.asyncio
async def test_async_event_bus_awaits_handlers_in_registration_order():
    events = EventBus()
    seen = []

    async def first(event):
        seen.append(("first", event.text))

    def second(event):
        seen.append(("second", event.text))

    events.on("text.delta", first)
    events.on("*", second)

    await events.aemit(TextDelta(text="hello"))

    assert seen == [("first", "hello"), ("second", "hello")]


def test_temporary_handler_does_not_remove_an_existing_registration():
    events = EventBus()
    seen = []
    events.on("text.delta", seen.append)

    with events.temporary_handler("text.delta", seen.append):
        events.emit(TextDelta(text="inside"))
    events.emit(TextDelta(text="after"))

    assert [event.text for event in seen] == ["inside", "after"]


@pytest.mark.asyncio
async def test_event_buffer_keeps_latest_matching_events_and_detaches():
    events = EventBus()
    with events.buffer("text.delta", max_events=2) as pending:
        events.emit(TextDelta(text="one"))
        await events.aemit(TextDelta(text="two"))
        events.emit(TextDelta(text="three"))
        await events.aemit(TextDelta(text="four"))
        assert pending.popleft().text == "three"

    events.emit(TextDelta(text="after"))
    assert [event.text for event in pending] == ["four"]
