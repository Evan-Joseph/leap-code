# Single-Source-of-Truth (SSOT) reproducibility orchestration for LEAP / VLM-Planner
PYTHON ?= python3
MANUSCRIPT_FIG_SCRIPT ?= ../Neurocomputing 2026/图表/BuildRevisionFiguresSSOT.py

.PHONY: hygiene-check verify-frozen-data verify-r3-3 ssot-tables ssot-figures all-offline

hygiene-check:
	$(PYTHON) -c 'import re, sys; from pathlib import Path; cd=Path("."); bp=[]; be=[]; \
	targets=[p for sub in ("scripts","configs") if (cd/sub).exists() for p in (cd/sub).rglob("*") if p.is_file() and p.suffix in (".py",".sh")]; \
	[bp.append(str(f)) for f in targets if ("/Users/joseph" in f.read_text(errors="replace") or "/root/autodl-tmp" in f.read_text(errors="replace"))]; \
	[be.append(str(f)) for f in targets if f.suffix==".py" and re.search(r"except[^:\n]*:\s*\n\s*pass\b", f.read_text(errors="replace"))]; \
	print("hygiene:", {"checked_files": len(targets), "bad_paths": bp, "bad_except_pass": be}); sys.exit(1 if (bp or be) else 0)'

verify-frozen-data:
	$(PYTHON) -c 'import csv, json; from pathlib import Path; \
	base=Path("docs/LEAP_1228_final"); \
	recheck=list(csv.DictReader((base/"LEAP_20261228_recheck.csv").open())); \
	paired=list(csv.DictReader((base/"LEAP_paired_1228.csv").open())); \
	tasks=list(csv.DictReader((base/"LEAP_tasks_1228.csv").open())); \
	edge=list(csv.DictReader(Path("docs/LEAP_edge_1228.csv").open())); \
	xgram=json.loads((base/"LEAP_xgrammar_latency_1228.json").read_text()); \
	r19=json.loads((base/"LEAP_r1_9_closed_source_audit.json").read_text()); \
	assert len(recheck)==40, f"expected 40 vLLM runs, got {len(recheck)}"; \
	assert len(paired)==150 and len({r["contrast"] for r in paired})==30, f"expected 150 paired rows (30x5), got {len(paired)}"; \
	assert len(tasks)==1350, f"expected 1350 task rows (30x45), got {len(tasks)}"; \
	assert len(edge)==20, f"expected 20 hardware configs (18 GPU + 2 MPS), got {len(edge)}"; \
	assert len(xgram)>=6, "expected XGrammar latency entries"; \
	assert "/Users/joseph" not in json.dumps(r19), "hardcoded path detected in r1_9 audit"; \
	print("[FROZEN DATA OK]", {"vllm_runs": len(recheck), "paired_contrasts": len(paired), "task_rows": len(tasks), "edge_configs": len(edge), "xgrammar_entries": len(xgram)})'

verify-r3-3:
	$(PYTHON) scripts/audit/verify_r3_3_minimal_examples.py

ssot-tables:
	$(PYTHON) scripts/audit/build_neucom_revision_ssot.py

ssot-figures: ssot-tables
	@if [ -f "$(MANUSCRIPT_FIG_SCRIPT)" ]; then \
		$(PYTHON) "$(MANUSCRIPT_FIG_SCRIPT)"; \
	else \
		echo "[SKIP] Manuscript figure script not present in standalone clone: $(MANUSCRIPT_FIG_SCRIPT)"; \
	fi

all-offline: hygiene-check verify-frozen-data verify-r3-3 ssot-figures
