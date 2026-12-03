# Functional tests (18/18 passed, 2026-12-03 02:54)

| ID | Scenario | Expected | Obtained | Result |
|---|---|---|---|---|
| F01 | Service health | HTTP 200, HTTP ok | HTTP 200, status=ok | PASS |
| F02 | Greeting | HTTP 200, action=ANSWER, intent=greeting | HTTP 200, action=ANSWER, intent=greeting | PASS |
| F03 | Cluster question (synonym: kill) | HTTP 200, action=ANSWER, intent=cancel_job | HTTP 200, action=ANSWER, intent=cancel_job | PASS |
| F04 | Typo (helo) | HTTP 200, action=ANSWER, intent=greeting | HTTP 200, action=ANSWER, intent=greeting | PASS |
| F05 | Out-of-scope question | HTTP 200, action=ANSWER, intent=out_of_scope | HTTP 200, action=ANSWER, intent=out_of_scope | PASS |
| F06 | Screenshot only (SSH error) | HTTP 200, action=ANSWER, intent=connect_to_cluster, image_class=ssh_error | HTTP 200, action=ANSWER, intent=connect_to_cluster, image_class=ssh_error | PASS |
| F07 | Vague text + screenshot (out of memory) | HTTP 200, action=ANSWER, intent=out_of_memory, source=image | HTTP 200, action=ANSWER, intent=out_of_memory, source=image | PASS |
| F08 | Problem solved in two turns | HTTP 200, action=ANSWER, intent=thanks | HTTP 200, action=ANSWER, intent=thanks | PASS |
| F09 | Two failed solutions, escalation | HTTP 200, action=ESCALATE, ticket=True | HTTP 200, action=ESCALATE, ticket=9329BB2B | PASS |
| F10 | User asks for a person | HTTP 200, action=ESCALATE, ticket=True | HTTP 200, action=ESCALATE, ticket=30F13A24 | PASS |
| F11 | Not understood twice | HTTP 200, action=ESCALATE | HTTP 200, action=ESCALATE | PASS |
| F12 | Goodbye closes the conversation | HTTP 200, action=CLOSE | HTTP 200, action=CLOSE | PASS |
| F13 | Empty request | HTTP 400 | HTTP 400, error="Send a message in 'text', a screenshot in 'image', or both." | PASS |
| F14 | File that is not an image | HTTP 415 | HTTP 415, error="Unsupported file type. Use one of: .bmp, .jpeg, .jpg, .png, .webp." | PASS |
| F15 | Corrupt image | HTTP 415 | HTTP 415, error="The file is not a valid image." | PASS |
| F16 | Image over 5 MB | HTTP 413 | HTTP 413, error="The file is too large (maximum 5 MB)." | PASS |
| F17 | Request without API key | HTTP 401 | HTTP 401, error="Invalid or missing API key." | PASS |
| F18 | Monitoring metrics | HTTP 200, total_requests | HTTP 200, total_requests=22 | PASS |
