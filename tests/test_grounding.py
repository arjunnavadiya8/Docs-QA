from app.grounding import unsupported

DOCS = "The field `maxSurge` defaults to 25%.\nspec:\n  replicas: 3\n  image: nginx:1.14.2"


def test_supported_answer_passes():
    answer = (
        "1. The default of `maxSurge` is **25%**, which works well for many people.\n"
        "2. For example:\n```yaml\nspec:\n  replicas: 3\n  image: nginx:1.14.2\n```"
    )
    assert unsupported(answer, DOCS) == set()


def test_wrong_number_is_found():
    assert unsupported("It defaults to 2%.", DOCS) == {"2"}


def test_invented_example_is_found():
    assert "emptydir" in unsupported("```yaml\nvolumes:\n- emptyDir: {}\n```", DOCS)
    assert unsupported("Set `minSurge`.", DOCS) == {"minsurge"}


def test_names_from_the_question_are_allowed():
    assert unsupported("Scale `web` to 7 replicas.", f"{DOCS}\nHow do I scale web to 7?") == set()
