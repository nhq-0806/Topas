# Legacy MetaGPT SOP Prompts

These files are extracted from the legacy/static SOP path in `MetaGPT`, not from the newer MGX/RoleZero dynamic routing prompts in `research_testbed/metagpt_prompts`.

Important distinction: in legacy SOP, each role system prompt is the short Role prefix from `metagpt/roles/role.py`; the long task-specific instructions live in action prompts such as `WritePRD`, `WriteDesign`, `WriteTasks`, `WriteCode`, and `WriteTest`.

Nominal SOP order: ProductManager(Alice) -> Architect(Bob) -> ProjectManager(Eve) -> Engineer(Alex) -> QaEngineer(Edward).

Files:
- `ProductManager_Alice.txt`
- `Architect_Bob.txt`
- `ProjectManager_Eve.txt`
- `Engineer_Alex.txt`
- `QaEngineer_Edward.txt`
