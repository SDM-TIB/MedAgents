"""Stages 0-3 of the answering system and the paired audience rendering.

Each module is one runnable configuration of the same harness:

    python -m step3.s2_answer_stages.s0_closed    --model <m> --benchmark <file>
    python -m step3.s2_answer_stages.s1_text_rag  --model <m> --benchmark <file>
    python -m step3.s2_answer_stages.s2_mm_rag    --model <m> --benchmark <file>
    python -m step3.s2_answer_stages.s3_agent     --model <m> --benchmark <file> [--images off] [--skills auto]
    python -m step3.s2_answer_stages.render       --model <m> --benchmark <file> --source <responses.jsonl> --skills ...
"""
