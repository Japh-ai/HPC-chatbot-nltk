from conftest import SAMPLES
from src.agent import ANSWER, ASK_CLARIFICATION, CLOSE, ESCALATE, Conversation


def talk(agent, *messages):
    """Send (text, image) messages in one conversation and return the agent's results."""
    conversation = Conversation()
    return [agent.handle(conversation, text=text, image=image) for text, image in messages]


def test_answers_a_question_and_asks_for_feedback(agent):
    [result] = talk(agent, ("how do I kill a job?", None))
    assert result["action"] == ANSWER
    assert result["intent"] == "cancel_job"
    assert result["reply"].endswith("Did that solve your problem?")


def test_confirmation_closes_the_problem(agent):
    results = talk(agent, ("how do I kill a job?", None), ("yes, thanks", None))
    assert results[-1]["intent"] == "thanks"
    assert results[-1]["state"]["problem"] is None


def test_escalates_after_two_failed_solutions(agent):
    results = talk(agent, ("my job ran out of memory", None), ("no", None), ("it still doesn't work", None))
    assert [r["action"] for r in results] == [ANSWER, ANSWER, ESCALATE]
    assert results[-1]["ticket"]["problem"] == "out_of_memory"


def test_asks_for_clarification_then_escalates(agent):
    results = talk(agent, ("asdf qwer", None), ("qwert asdfg", None))
    assert [r["action"] for r in results] == [ASK_CLARIFICATION, ESCALATE]


def test_escalates_when_the_user_asks_for_a_person(agent):
    [result] = talk(agent, ("I want to talk to a person", None))
    assert result["action"] == ESCALATE
    assert result["ticket"]["id"]


def test_question_with_still_is_not_a_complaint(agent):
    results = talk(agent, ("how do I submit a job?", None), ("is my job still running?", None))
    assert results[-1]["action"] == ANSWER
    assert results[-1]["intent"] == "check_job_status"


def test_screenshot_decides_the_answer(agent):
    [result] = talk(agent, ("my training stopped", SAMPLES / "out_of_memory.jpg"))
    assert result["source"] == "image"
    assert result["image_class"] == "out_of_memory"
    assert result["intent"] == "out_of_memory"


def test_goodbye_closes_the_conversation(agent):
    [result] = talk(agent, ("bye", None))
    assert result["action"] == CLOSE
