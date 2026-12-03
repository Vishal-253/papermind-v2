"""One offline smoke test of the pipeline: parse -> label -> analyse -> plan -> assemble."""
from papermind import analysis, generate
from papermind.ingest import parse_gate_key, parse_gate_paper
from papermind.nlp import bloom

PAGE = """Computer Science and Information Technology (CS1)
Organising Institute: IIT Roorkee Page 1 of 64
General Aptitude
Q.1 – Q.5 Carry ONE mark Each
Q.1
Which ONE of the following statements is FALSE about a stack?
(A)
It is LIFO
(B)
Push adds an element
(C)
Pop removes the bottom element
(D)
It can be built from an array
Q.2
The number of edges in a tree with 10 vertices is ______ .
"""
KEY = "Q. No.\nSession\nQ. Type\nSection\nKey/Range\nMarks\n1\n1\nMCQ\nGA\nC\n1\n2\n1\nNAT\nCS-1\n9 to 9\n1\n"


def test_pipeline(monkeypatch):
    monkeypatch.setattr("papermind.config.GEMINI_API_KEY", "")  # offline: no network in tests
    qs = parse_gate_paper([PAGE])
    assert [q["qno"] for q in qs] == ["1", "2"] and len(qs[0]["options"]) == 4 and not qs[1]["options"]
    key = parse_gate_key([KEY])
    assert key["1"]["answer"] == "C" and key["2"] == {"qtype": "NAT", "section": "CS", "answer": "9 to 9", "marks": 1.0}
    assert bloom(qs[0]["text"]) == "Analyze"

    rows = [dict(id=i, paper_id=y, year=y, title=f"GATE {y} CS1", exam="GATE", qno=str(i), text=f"Consider a demand paging system {i}",
                 options=[], qtype="NAT", marks=2.0, section="CS", answer="1", unit="Operating System",
                 topic="Memory management and virtual memory: paging, page replacement", bloom="Apply", has_figure=0)
            for i, y in enumerate([2024, 2025, 2025, 2026], 1)]
    stats = analysis.analyze(rows)
    assert stats["units"][0]["unit"] == "Operating System" and stats["topics"][0]["hot_score"] == 100

    req = generate.parse_request_offline("mid-sem paper for OS")
    assert (req.exam, req.units) == ("MIDSEM", ["Operating System"])
    paper = generate.generate_paper(req, rows, seed=0)  # offline: filled from past questions
    assert paper["total_marks"] == 30 and paper["validation"]["questions"] == "4/10"  # shortfall is reported, not hidden
    assert not paper["validation"]["marks_ok"]


def test_generate_from_selected_papers(monkeypatch):
    import pytest
    from fastapi import HTTPException
    from pydantic import ValidationError

    from papermind import app, db

    monkeypatch.setattr("papermind.config.GEMINI_API_KEY", "")
    con = db.connect(":memory:")
    monkeypatch.setattr(app, "con", con)
    question = {
        "qno": "1", "qtype": "MCQ", "marks": 2, "section": "CS", "answer": "A",
        "options": ["(A) One", "(B) Two", "(C) Three", "(D) Four"], "bloom": "Apply",
    }
    selected = db.add_paper(con, "GATE", "gate_cs", 2024, "Selected paper", "selected.pdf", [
        question | {"text": "A question on virtual memory from the selected paper", "unit": "Operating System",
                    "topic": "Memory management and virtual memory: paging, page replacement"},
    ])
    excluded = db.add_paper(con, "GATE", "gate_cs", None, "Excluded paper", "excluded.pdf", [
        question | {"text": "An excluded question on virtual memory", "unit": "Operating System",
                    "topic": "Memory management and virtual memory: paging, page replacement"},
        question | {"qno": "2", "text": "An excluded question on SQL", "unit": "Databases", "topic": "SQL"},
    ])
    other_area = db.add_paper(con, "GATE", "gate_da", 2024, "DA paper", "da.pdf", [
        question | {"text": "A DA question", "unit": "Linear Algebra", "topic": "Vectors"},
    ])
    empty_paper = db.add_paper(con, "GATE", "gate_cs", 2024, "Empty paper", "empty.pdf", [])

    seen = []
    analyze = analysis.analyze

    def capture_analysis(rows):
        seen.append({row["paper_id"] for row in rows})
        return analyze(rows)

    monkeypatch.setattr(analysis, "analyze", capture_analysis)
    result = app.generate_paper(app.GenerateIn(request="set of 1 qs", paper_ids=[selected], seed=1))
    assert seen == [{selected}]
    assert result["source_paper_ids"] == [selected]
    assert app.generated_one(result["id"])["source_paper_ids"] == [selected]
    [question] = result["sections"][0]["questions"]
    assert "selected paper" in question["text"]
    assert question["unit"] == "Operating System"
    assert question["ref"] == "Selected paper Q1"

    with monkeypatch.context() as mock:
        mock.setattr("papermind.config.GEMINI_API_KEY", "test-only")

        prompts = []

        def fake_model(prompt, schema, **kwargs):
            if schema is generate.ExamRequest:
                return generate.ExamRequest(area="gate_cs", exam="PRACTICE", num_questions=1)
            assert schema is generate.GenBatch
            prompts.append(prompt)
            return generate.GenBatch(questions=[])

        mock.setattr("papermind.llm.generate", fake_model)
        result = app.generate_paper(app.GenerateIn(request="set of 1 qs", paper_ids=[selected], seed=1))
        assert result["validation"]["from_past_papers"] == 1
        assert len(prompts) == 1 and "Selected paper" in prompts[0]
        assert "Excluded paper" not in prompts[0] and "SQL" not in prompts[0]
        assert seen[-1] == {selected}

    app.generate_paper(app.GenerateIn(request="4 questions practice set", seed=1))
    assert seen[-1] == {selected, excluded}

    for bad_ids in ([9999], [empty_paper], [selected, other_area]):
        with pytest.raises(HTTPException) as exc_info:
            app.generate_paper(app.GenerateIn(request="set of 1 qs", paper_ids=bad_ids))
        assert exc_info.value.status_code == 422
    with pytest.raises(ValidationError):
        app.GenerateIn(request="set of 1 qs", paper_ids=[])
    with pytest.raises(HTTPException) as exc_info:
        app.generate_paper(app.GenerateIn(request="DBMS practice", paper_ids=[selected]))
    assert exc_info.value.status_code == 422
