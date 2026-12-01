\# Handoff: LV agent homework (status 27 Nov)



\## Setup (each person)

1\. Own SAIA key: https://saia.gwdg.de/keys (never share keys)

2\. Unzip the StudIP/GitHub repo, create a venv in pandp, pip install -r requirements.txt, pip install -e . --no-deps

3\. Create pandp/.env with OPENAI\_API\_KEY, OPENAI\_BASE\_URL=https://chat-ai.academiccloud.de/v1, MODEL=openai/qwen3.6-35b-a3b

4\. Copy these files into the repo root (next to lv\_sim.py)

5\. Run order: hw\_truth.py -> collect.py -> compare.py -> fit\_collected2.py



\## Done

\- API access, CrewAI example works

\- witness.py: mock witness (10% noise, rounding, 10% silence)

\- collect.py: agent asks t=0..45, parses, validates; 38 usable rows, 0 swaps

\- SINDy: given method fails on this data; integral-form fit (fit\_collected2.py) gets the right qualitative cycles but period is \~25% off



\## Still to do

1\. Architecture diagram (due 2 Dec)

2\. Replace witness.py with real Element messaging (needs group admin rights from lecturer)

3\. RL model + optimal hunt\_rate simulation (lecturer's RL code not uploaded yet)

4\. Improve data: ask every 0.5 time units or several runs with different seeds

5\. Final graphs: collected data, SINDy performance, RL policy simulation

6\. Slides for the next meeting (2 Dec)



\## Known problems

\- collect.py uses a loop; the LLM only parses replies

\- Low counts (prey < 10) are almost uninformative after rounding

\- Fit B overfits the second cycle; use A as the model for RL

