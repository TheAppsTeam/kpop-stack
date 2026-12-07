import pytest

from gsd.runtime.language_bindings import Voice, parse

SCRIPT = """
// my assistant
voice Nova {
    identity: persistent;
    generation: stochastic;
    context: semantic + acoustic;
    continuity: continuous;
    variation: adaptive;
    articulation: contextual;
    streaming: full_duplex;
    dna: "voices/nova.pt";
    model: "runs/gsd/latest.pt";
    codec: "pocket:english";
}

Nova.speak("Привет, \\"мир\\"!", output: "hello.wav");
Nova.converse(input: microphone, output: speaker, interruption: natural, state: persistent);
"""


def test_parse_voice_and_calls():
    voices, calls = parse(SCRIPT)
    spec = voices["Nova"]
    assert spec.context == ("semantic", "acoustic")
    assert spec.streaming == "full_duplex" and spec.variation == "adaptive"
    assert [c.method for c in calls] == ["speak", "converse"]
    assert calls[0].args == ['Привет, "мир"!'] and calls[0].kwargs == {"output": "hello.wav"}
    assert calls[1].kwargs["interruption"] == "natural"


def test_validation_errors():
    with pytest.raises(ValueError):
        parse('voice X { identity: persistent; streaming: telepathy; dna: "x.pt"; }')
    with pytest.raises(SyntaxError):
        parse("voice X { colour: blue; }")
    with pytest.raises(ValueError):
        parse("voice X { identity: persistent; }")  # persistent needs dna/reference
    with pytest.raises(SyntaxError):
        parse("voice X { identity: zero_shot ")


def test_numeric_variation_and_python_api():
    voices, _ = parse("voice Y { identity: zero_shot; variation: 0.5; generation: deterministic; }")
    assert voices["Y"].variation == 0.5 and voices["Y"].effective_variation == "fixed"
    v = Voice.declare("Z", identity="zero_shot", context=["semantic"])
    assert v.spec.context == ("semantic",)
