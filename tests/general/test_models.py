from the_framework.agent.models.responses import Message


def test_message_uses_api_text_types_for_each_role():
    assert Message.from_text("user", "hello").content[0].type == "input_text"
    assert Message.from_text("developer", "notice").content[0].type == "input_text"
    assert Message.from_text("assistant", "hello").content[0].type == "output_text"
