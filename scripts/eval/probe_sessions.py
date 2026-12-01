#!/usr/bin/env python3
"""Prefix-cache capacity gate for probe_all.sh: four conversations of about
6K tokens take three turns, a round at a time, and every follow-up must answer
in a quarter of the opening turn's time or less (issue #51: a preset whose
snapshot slots hold fewer conversations than its request slots re-reads the
whole history on each turn, and a three-turn single-conversation gate passes).

  python scripts/eval/probe_sessions.py --port 23334
"""
import os
import sys

here = os.path.dirname(os.path.abspath(__file__))
os.execv(sys.executable, [sys.executable, os.path.join(here, "probe_interleaved_sessions.py"),
                          "--sessions", "4", "--tokens", "6000", "--turns", "3", "--concurrent", "--gate",
                          *sys.argv[1:]])
