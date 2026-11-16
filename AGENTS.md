# Igris Personal Assistant – AGENTS.md

**Project:** Igris Personal Assistant  
**Architecture:** Multi-agent personal AI assistant  
**Deployment:** Local-first  
**Backend:** Python 3.12+ / FastAPI  
**Frontend:** Next.js App Router / TypeScript  
**Agent Framework:** LangChain `create_agent` / LangGraph  
**Orchestration:** Supervisor with specialist agents exposed as tools  
**Structured Outputs:** Pydantic v2  
**Integrations:** Model Context Protocol (MCP)  
**Database:** PostgreSQL (Milestone 4 – Deferred)  
**Vector Database:** Qdrant (Milestone 4 – Deferred)  
**Timezone:** Asia/Karachi  
**Initial Model Strategy:** Hybrid cloud/local  
**Current Development Priority:** Milestone 1 – Supervisor + Personal Agent

---

# 1. Project Vision

Build Igris, an intelligent, autonomous personal AI assistant capable of managing personal, professional, technical and financial activities.

Igris should eventually support:

- Gmail intelligence and email categorisation.
- Google Calendar and meeting management.
- Google Maps and Places.
- PDF, DOCX and document intelligence.
- Job discovery and career management.
- CV analysis and updates.
- Software engineering assistance.
- Personal finance, budgets and savings.
- Persistent personal memory.
- RAG-based personal knowledge retrieval.
- WhatsApp notifications and approvals.
- Natural speech-to-speech conversations.

Igris should behave as an agentic assistant, not merely a conversational chatbot.

It must:

1. Understand user intent.
2. Plan tasks.
3. Delegate to specialist agents.
4. Execute tools with appropriate permissions.
5. Collect evidence.
6. Evaluate specialist results.
7. Request revisions when necessary.
8. Obtain human approval for consequential actions.
9. Present verified results.

The initial application must run locally on the developer's machine.

**Development principle:** Build a reliable, testable foundation before introducing additional agents and infrastructure.

# 2. Core Architecture

## 2.1 Supervisor Agent

Igris Supervisor is the central orchestration agent.

Use LangChain `create_agent` running on LangGraph.

Responsibilities:

- Understand user requests.
- Determine task complexity.
- Identify appropriate specialists.
- Break complex requests into subtasks.
- Delegate work to specialist agents.
- Receive structured specialist reports.
- Evaluate completed work.
- Request revisions when necessary.
- Manage approval requirements.
- Produce the final response.

The Supervisor must expose specialist agents as tools.

Example conceptual architecture:

```python
supervisor_tools = [
    call_personal_agent,
    evaluate_agent_task,
    get_agent_benchmark,
    get_agent_performance,
]
```

The Supervisor must not directly access unrestricted Google credentials or raw external API clients.

Do not introduce a separate orchestration framework unless a demonstrated technical requirement justifies it.

## 2.2 Specialist Agents

Each specialist must have:

- Independent system prompt.
- Pydantic input schema.
- Pydantic output schema.
- Independent MCP tool registry.
- Explicit permissions.
- Independent error handling.
- Evaluation benchmarks.
- Observable execution metadata.

Specialist agents must be reusable and independently testable.

The first specialist is Personal Agent.

Future specialists:

- Career Agent.
- Coding Agent.
- Finance Agent.
- Research Agent.

Only implement specialists belonging to the current milestone.

## 2.3 Specialist Agents as Supervisor Tools

Specialists must be exposed as callable tools to the Supervisor.

The Supervisor should invoke the specialist using a validated Pydantic input contract.

Conceptual example:

```python
class SpecialistTaskInput(BaseModel):
    task_id: str
    objective: str
    instructions: str
    context: RuntimeContext
    permissions: list[str]
    expected_output: str
```

The specialist must return a validated report.

```python
class SpecialistTaskReport(BaseModel):
    task_id: str
    agent_name: str
    status: TaskStatus
    summary: str
    result: dict
    evidence: list[EvidenceReference]
    tool_metadata: list[ToolExecutionMetadata]
    proposed_actions: list[ProposedAction]
    approval_required: bool
    warnings: list[str]
    errors: list[str]
```

The actual implementation must use appropriate typed schemas instead of relying on arbitrary dictionaries wherever possible.

Each specialist maintains its own MCP client connections and tool registry.

The Supervisor receives the specialist's structured output, not unrestricted access to its internal tools.

## 2.4 Structured Agent Communication

All agent-to-agent communication must use validated Pydantic v2 models.

Do not use unstructured prose as the primary orchestration contract.

Task statuses:

- pending
- running
- completed
- failed
- needs_approval
- needs_revision

Evaluation outcomes:

- accepted
- rejected
- needs_revision
- needs_human_approval

Every report must include:

- Task ID.
- Agent name.
- Status.
- Summary.
- Structured result.
- Evidence references.
- Tool execution metadata.
- Proposed actions.
- Approval requirements.
- Warnings.
- Errors.

Validate specialist output before passing it to the Supervisor.

## 2.5 Reasoning and Observability

Do not request, extract, expose or persist private model Chain-of-Thought or hidden reasoning tokens.

The Supervisor should receive sufficient observable information to evaluate specialist performance.

Use:

- Task plans.
- Decision summaries.
- Tool calls and results.
- Evidence references.
- Validation results.
- Confidence assessments.
- Failure explanations.
- Execution timelines.

Keep internal model reasoning separate from application observability.

# 3. Shared Runtime Context

All agents must receive a shared runtime context.

Required information:

- Current UTC timestamp.
- Current local timestamp.
- User timezone.
- Current local date.
- User preferences, when available.
- Task ID.
- Conversation ID.
- Available permissions.
- Approval policies.
- Relevant memory references, when implemented.

Default timezone:

```python
Asia/Karachi
```

Requirements:

- Use timezone-aware datetime objects.
- Never hardcode the current date in system prompts.
- Resolve tomorrow, next Monday and similar expressions using runtime time.
- Use UTC for internal timestamps.
- Preserve the original timezone for calendar events.
- Provide current time to every specialist invocation.
- Refresh the runtime timestamp when starting a new task.

Memory references must remain optional until Milestone 4.

# 4. Personal Agent – Milestone 1

Personal Agent is the first specialist.

It must support four capabilities:

1. Gmail intelligence.
2. Google Calendar.
3. Document intelligence.
4. Google Maps and Places.

Personal Agent must be exposed as a tool to the Supervisor.

## 4.1 Google Integration Architecture

Separate Google API communication from agent orchestration.

Intended structure:

```text
integrations/
└── google/
    ├── auth/
    │   ├── oauth.py
    │   ├── token_store.py
    │   └── scopes.py
    ├── gmail/
    │   ├── client.py
    │   ├── service.py
    │   └── schemas.py
    ├── calendar/
    │   ├── client.py
    │   ├── service.py
    │   └── schemas.py
    └── maps/
        ├── places_client.py
        ├── routes_client.py
        └── schemas.py

mcp_servers/
├── gmail/
├── calendar/
├── documents/
└── places/
```

The architecture must follow:

```text
Google APIs
    ↓
Google Integration Services
    ↓
MCP Servers
    ↓
Personal Agent MCP Client
    ↓
Personal Agent
    ↓
Supervisor Tool
    ↓
Supervisor Evaluator
    ↓
Next.js Interface
```

Google SDK calls must not be embedded directly in agent prompts or orchestration code.

## 4.2 Gmail Integration

Use the official Gmail API.

Initial capabilities:

- Search emails.
- Retrieve email messages.
- Retrieve email threads.
- Read unread emails.
- Categorise emails.
- Summarise conversations.
- Extract attachment metadata.
- Download authorised attachments.

Initial MCP tools:

- `search_emails`
- `get_email`
- `get_email_thread`
- `list_unread_emails`
- `categorise_emails`
- `summarise_email_thread`
- `list_email_attachments`
- `download_email_attachment`

Initial email categories:

- Job opportunities.
- Important.
- Meetings.
- Personal.
- Newsletters.
- Action required.
- Other.

Return actual Gmail message IDs and thread IDs.

Do not fabricate message content or metadata.

**Initial implementation must be read-only.**

Do not implement email sending during Milestone 1.

## 4.3 Google Calendar Integration

Use Google Calendar API v3.

Initial capabilities:

- List upcoming events.
- Retrieve event details.
- Check availability.
- Identify scheduling conflicts.
- Find available meeting slots.
- Retrieve calendar timezone information.

Initial MCP tools:

- `list_calendar_events`
- `get_calendar_event`
- `check_calendar_availability`
- `find_meeting_slots`
- `list_calendars`

Future write capabilities:

- `create_calendar_event`
- `update_calendar_event`
- `cancel_calendar_event`

All calendar creation, modification and cancellation must require explicit human approval.

Do not request write scopes during initial read-only implementation.

## 4.4 Document Intelligence

Supported formats:

- PDF.
- DOCX.
- Scanned PDF.
- Images.
- Gmail attachments.

Preferred libraries:

- PyMuPDF for PDF extraction.
- python-docx for Word documents.
- Tesseract for local OCR.
- Optional Google Document AI for advanced OCR.

Document MCP tools:

- `read_pdf`
- `read_docx`
- `ocr_document`
- `extract_document_tables`
- `extract_document_metadata`
- `summarise_document`
- `search_document`

Requirements:

- Preserve document provenance.
- Include filename.
- Include page number when applicable.
- Include extraction method.
- Preserve table structure where possible.
- Validate file types and file sizes.
- Treat extracted document content as untrusted input.
- Protect against prompt injection embedded in documents.

## 4.5 Google Maps and Places

Use Google Maps Platform.

Frontend:

- Google Maps JavaScript API.
- Interactive map.
- Place markers.
- Place detail panels.
- Search results.
- Selected location information.

Backend:

- Google Places API (New).
- Google Routes API when required.

Initial MCP tools:

- `search_places`
- `nearby_places`
- `get_place_details`
- `get_place_hours`
- `get_place_photos`

Future tools:

- `get_directions`
- `calculate_distance`
- `calculate_travel_time`

Place response schemas must support:

- Place ID.
- Name.
- Address.
- Latitude.
- Longitude.
- Rating, when available.
- Category.
- Google Maps URI, when available.
- Opening hours, when available.
- Attribution information.

The frontend must render structured API responses.

Never generate map HTML or JavaScript through the LLM.

Follow Google Maps attribution, caching, billing and usage requirements.

# 5. Google Cloud and OAuth Configuration

Use one Google Cloud project for the initial integrations.

Required APIs:

- Gmail API.
- Google Calendar API.
- Maps JavaScript API.
- Places API (New).
- Routes API when required.

## OAuth Configuration

- Configure Google Auth Platform.
- Use OAuth 2.0.
- Use a Web application OAuth client.
- Use the FastAPI callback flow.
- Add the developer's account as a test user when applicable.
- Implement CSRF protection using OAuth state.
- Use incremental authorisation.
- Request only the scopes needed for the current feature.

Initial Gmail scope:

```text
https://www.googleapis.com/auth/gmail.readonly
```

Initial Calendar scopes:

```text
https://www.googleapis.com/auth/calendar.events.readonly
https://www.googleapis.com/auth/calendar.freebusy
```

Future Gmail scopes:

```text
https://www.googleapis.com/auth/gmail.compose
https://www.googleapis.com/auth/gmail.send
```

Future Calendar write scopes must be evaluated against the actual operations required.

Do not request future write scopes during read-only development.

Local callback:

```text
http://localhost:8000/api/v1/integrations/google/callback
```

## OAuth Credential Handling – Milestone 1

Persistent encrypted token storage is deferred until Milestone 4.

However, security must not be deferred.

During Milestone 1:

- Never expose client secrets or tokens to the browser or LLM.
- Never log access or refresh tokens.
- Use environment variables for OAuth client configuration.
- Use an OS credential store such as macOS Keychain for temporary local refresh-token storage where appropriate.
- Alternatively, use memory-only credentials and re-authorise after restart.
- Do not introduce a custom `TOKEN_ENCRYPTION_KEY` infrastructure.
- Do not store refresh tokens in plaintext files.
- Document the temporary credential strategy.
- Design the token-store interface so persistent encrypted storage can replace it in Milestone 4 without changing Google services.

Persistent encrypted token storage, rotation and recovery belong to Milestone 4.

## Google Maps Credentials

Use separate browser and backend API keys.

Environment variables:

```bash
NEXT_PUBLIC_GOOGLE_MAPS_API_KEY=
GOOGLE_MAPS_SERVER_API_KEY=
```

Browser key:

- Restrict using HTTP referrers.
- Restrict to required browser APIs.
- Never treat it as a secret.

Backend key:

- Never expose through Next.js.
- Restrict to required APIs.
- Apply server IP restrictions when practical.
- Configure billing and usage monitoring.

Do not print credentials during testing.

# 6. MCP Architecture

Use the official Python MCP SDK.

Before implementation, inspect the installed SDK version and current official documentation.

Do not blindly upgrade an existing working SDK or introduce breaking changes.

Create independent MCP servers:

- Gmail.
- Calendar.
- Documents.
- Places.

Each MCP server must implement:

- Typed input schemas.
- Typed output schemas.
- Async-compatible operations.
- Authentication management.
- Permission validation.
- Timeouts.
- Error handling.
- Structured logging.
- Tool-level validation.

Personal Agent consumes tools through its own MCP client layer.

The Supervisor must not receive unrestricted access to MCP servers or Google credentials.

MCP tools must independently enforce permissions rather than relying on system prompts.

Use the appropriate transport for local development. Prefer isolated local processes with stdio where suitable, or authenticated Streamable HTTP where a separate service boundary is needed.

# 7. Supervisor Evaluator

Every completed specialist task must be evaluated before finalisation.

Evaluation criteria:

- Task completion.
- Correctness.
- Evidence quality.
- Schema validity.
- Tool execution success.
- Policy compliance.
- Completeness.
- User intent satisfaction.

Supervisor evaluation tools:

- `evaluate_agent_task`
- `get_agent_benchmark`
- `get_agent_performance`

## Evaluation Process

```text
User Request
     ↓
Supervisor
     ↓
Specialist Tool
     ↓
Specialist Execution
     ↓
Structured Report
     ↓
Supervisor Evaluator
     ↓
  ┌───────────────┐
  │               │
Accepted       Rejected
  │               │
  ↓               ↓
Finalise       Revision
                  │
                  ↓
             Specialist
```

The evaluator must:

1. Validate the Pydantic report.
2. Verify that required evidence exists.
3. Check task completion.
4. Inspect tool errors and warnings.
5. Check permissions and policy compliance.
6. Assess whether the result satisfies the original request.
7. Return a structured evaluation.

Use deterministic validation wherever possible.

An LLM-based evaluator may assess semantic correctness, but must not replace deterministic checks.

Never accept unsupported claims simply because an agent reports success.

Maintain versioned evaluation datasets and regression tests.

# 8. Human Approval and Permissions

Classify tools into three categories.

**READ**

- Search emails.
- Read calendar.
- Search Places.
- Read documents.

**PROPOSE**

- Draft an email.
- Prepare a calendar event.
- Prepare financial transactions.
- Prepare external communications.

**EXECUTE**

- Send email.
- Create or modify calendar events.
- Send WhatsApp messages.
- Perform financial transactions.

Consequential execution requires explicit approval.

Approval must apply to the exact proposed action and parameters.

Approval records should eventually include:

- Action ID.
- User ID.
- Requested action.
- Target resource.
- Proposed parameters.
- Expiry.
- Approval status.
- Execution status.

Use LangGraph interrupts for human-in-the-loop workflows where appropriate.

During Milestone 1, keep the initial integrations read-only. Do not build a database-backed approval system prematurely.

Future WhatsApp approval workflows belong to Milestone 5.

# 9. Memory and RAG – Deferred

**Do not implement Memory or RAG during Milestones 0–3.**

Milestone 4 will introduce:

- PostgreSQL for structured application data.
- Qdrant for vector retrieval.
- LlamaIndex for RAG orchestration where appropriate.
- Persistent encrypted OAuth token storage.
- Conversation history.
- Long-term user memory.

Memory categories:

- User profile.
- Preferences.
- Professional history.
- Projects.
- Decisions.
- Long-term facts.
- Task history.

Required capabilities:

- Document ingestion.
- Chunking.
- Embedding generation.
- Metadata filtering.
- Semantic retrieval.
- Hybrid search where beneficial.
- Source references.
- Memory update policies.
- User-controlled memory.

Do not store secrets or unnecessary sensitive information in semantic memory.

# 10. Backend and Frontend Engineering

## Backend

- Python 3.12+.
- FastAPI.
- Pydantic v2.
- Async-first design.
- Async HTTP clients.
- LangChain `create_agent`.
- LangGraph.
- MCP clients and servers.

PostgreSQL, Qdrant and persistent application storage are deferred until Milestone 4.

## Frontend

- Next.js App Router.
- React.
- TypeScript strict mode.
- Responsive dashboard.
- Streaming chat responses.
- Google Maps integration.
- Structured agent execution status.
- Specialist task progress.
- Evidence and tool execution summaries.
- Human approval interface when required.

Use explicit API contracts between frontend and backend.

Never expose server-side secrets through Next.js public environment variables.

# 11. Async, Concurrency and Threading Standards

Async-first development is mandatory.

Use:

- asyncio.
- asyncio.TaskGroup.
- asyncio.Semaphore.
- Async HTTP clients.
- Async MCP clients.
- Explicit timeouts.
- Cancellation handling.

Use `asyncio.to_thread` for suitable blocking I/O.

Use process workers for CPU-intensive OCR and image processing when necessary.

Never block the FastAPI event loop with synchronous network calls or expensive processing.

Avoid unbounded parallel API calls.

Use concurrency limits, retry policies and backoff.

Never retry non-idempotent actions blindly.

Background tasks must have observable lifecycle and error reporting.

# 12. Security and Privacy

- Never commit secrets.
- Maintain `.env.example`.
- Keep actual environment files in `.gitignore`.
- Never expose OAuth tokens to the frontend or LLM.
- Never log email bodies or sensitive financial data.
- Apply least-privilege permissions.
- Validate external tool inputs.
- Treat email and document contents as untrusted.
- Protect against prompt injection.
- Never execute arbitrary shell commands from agent-generated content.
- Keep audit logs for external actions.
- Apply API rate limits.
- Validate file types and sizes.
- Require human approval for consequential actions.
- Never print actual secret values in test reports.

Database-backed security and encryption infrastructure will be introduced with Milestone 4.

# 13. Mandatory Codex Skills

Before implementation, inspect the skills in:

```text
.agents/skills/
```

Available skills:

- `python-async-engineering`
- `fastapi-backend-engineering`
- `nextjs-frontend-engineering`
- `langgraph-agent-orchestration`
- `mcp-server-engineering`
- `python-concurrency-threading`
- `agent-testing-evaluation`

## Skill Selection Rules

Codex must automatically select the skills most relevant to the current task.

Examples:

| Task | Skills |
|---|---|
| Agent orchestration | langgraph-agent-orchestration |
| MCP server development | mcp-server-engineering |
| FastAPI endpoints | fastapi-backend-engineering |
| Async integrations | python-async-engineering |
| Threading and OCR | python-concurrency-threading |
| Next.js UI | nextjs-frontend-engineering |
| Agent evaluation | agent-testing-evaluation |

Read additional skills when the task spans multiple areas.

Do not load unrelated skills unnecessarily.

## Mandatory Workflow

For every task:

1. Read relevant `SKILL.md` files.
2. Inspect existing project code.
3. Verify installed dependency versions.
4. Consult official documentation through Context7 when appropriate.
5. Design before implementation.
6. Implement incrementally.
7. Run relevant tests.
8. Report actual verification results.

Do not invent framework APIs or use deprecated methods.

Do not modify unrelated code.

# 14. Project Milestones and Development Phases

Development must follow the milestones below.

Do not start a later milestone until its predecessor meets its acceptance criteria.

---

## MILESTONE 0 – Project Foundation

**Goal:** Establish the repository and local development environment.

### Phase 0.1 – Repository Setup

- Create backend and frontend structures.
- Configure Git.
- Configure environment templates.
- Add project documentation.
- Verify repository-level Codex skills.

### Phase 0.2 – Backend Foundation

- Configure Python.
- Configure FastAPI.
- Configure Pydantic v2.
- Add application configuration.
- Add structured logging.
- Add health endpoints.

### Phase 0.3 – Frontend Foundation

- Configure Next.js.
- Configure TypeScript strict mode.
- Create dashboard shell.
- Configure backend API communication.
- Add basic chat interface.

### Phase 0.4 – Local Development

- Configure local development commands.
- Configure service health checks.
- Document environment variables.
- Verify backend and frontend startup.

**Explicitly deferred:**

- PostgreSQL.
- Qdrant.
- Database migrations.
- Database-backed LangGraph persistence.
- Custom encryption infrastructure.

### Milestone 0 Acceptance Criteria

- Backend starts successfully.
- Frontend starts successfully.
- Frontend communicates with backend.
- Environment configuration is validated.
- Basic automated tests pass.
- Local development documentation is complete.

---

## MILESTONE 1 – Igris Supervisor and Personal Agent

**Goal:** Build the first complete agentic workflow.

### Phase 1.1 – Agent Contracts and Runtime Context

- Define Pydantic request schemas.
- Define Pydantic response schemas.
- Define shared runtime context.
- Implement structured specialist reports.
- Implement task status handling.
- Implement evidence references.
- Implement tool execution metadata.
- Add timezone-aware runtime information.

### Phase 1.2 – Igris Supervisor

- Implement Supervisor using LangChain `create_agent`.
- Configure Pydantic structured output.
- Add task planning.
- Add specialist tool registration.
- Add execution limits.
- Add error handling.
- Add structured response handling.
- Add observable execution traces.

### Phase 1.3 – Personal Agent

- Implement Personal Agent using `create_agent`.
- Expose Personal Agent as a Supervisor tool.
- Implement its independent MCP client registry.
- Connect specialist tools.
- Implement structured result reporting.
- Add permissions and tool validation.

### Phase 1.4 – Supervisor Evaluator

- Implement `evaluate_agent_task`.
- Implement `get_agent_benchmark`.
- Implement `get_agent_performance`.
- Add deterministic evaluation rules.
- Add evidence validation.
- Add acceptance and revision logic.
- Add regression tests.
- Test failed and incomplete specialist reports.

### Phase 1.5 – Google OAuth

- Configure Google Cloud project.
- Enable Gmail API.
- Enable Calendar API.
- Configure OAuth client.
- Implement OAuth consent flow.
- Implement callback endpoint.
- Implement scope management.
- Implement token refresh.
- Implement secure temporary local credential handling.
- Test token revocation.

Do not implement custom persistent encryption or database-backed token storage.

### Phase 1.6 – Gmail MCP

- Implement email search.
- Implement email retrieval.
- Implement thread retrieval.
- Implement unread email listing.
- Implement email categorisation.
- Implement thread summaries.
- Implement attachment metadata.
- Implement attachment retrieval.
- Verify read-only permissions.

### Phase 1.7 – Calendar MCP

- Implement event listing.
- Implement event retrieval.
- Implement free/busy checks.
- Implement scheduling suggestions.
- Implement timezone handling.
- Add approval architecture for future write operations.

### Phase 1.8 – Document Intelligence

- Implement PDF extraction.
- Implement DOCX extraction.
- Implement OCR.
- Implement table extraction.
- Implement metadata extraction.
- Preserve source references.
- Test scanned documents and attachments.

### Phase 1.9 – Google Maps and Places

- Enable Maps JavaScript API.
- Enable Places API (New).
- Configure separate browser and server keys.
- Implement Places MCP tools.
- Implement structured map responses.
- Build interactive Next.js map.
- Display agent search results as markers.
- Implement place detail panels.
- Verify attribution and API restrictions.

### Phase 1.10 – Integration and Acceptance

- Test Supervisor delegation.
- Test Personal Agent execution.
- Test MCP tool integration.
- Test evaluator acceptance.
- Test evaluator rejection.
- Test revision workflows.
- Test human approval boundaries.
- Test Google OAuth.
- Test Gmail search and retrieval.
- Test Calendar retrieval and availability.
- Test document extraction.
- Test OCR.
- Test Places search.
- Test map rendering.
- Test timezone handling.
- Run security and regression tests.

### Milestone 1 Acceptance Criteria

A user can ask Igris to:

1. Find important emails.
2. Categorise relevant emails.
3. Read email attachments.
4. Retrieve upcoming calendar events.
5. Check calendar availability.
6. Identify scheduling conflicts.
7. Read PDF and DOCX documents.
8. Search Google Places.
9. Display locations on an interactive map.

The Supervisor must delegate tasks to Personal Agent, receive validated structured reports, evaluate results and only then finalise responses.

All initial Google integrations must respect read-only permissions.

---

## MILESTONE 2 – Career and Coding Agents

**Goal:** Build professional and engineering assistance.

### Phase 2.1 – Career Agent

- Job discovery.
- Job relevance evaluation.
- Gmail job alert monitoring.
- CV analysis.
- CV updates and versioning.
- Application tracking.
- Interview preparation.
- Career counselling.
- Job market research.

### Phase 2.2 – Coding Agent

- Project repository analysis.
- GitHub integration.
- Codebase search.
- Implementation planning.
- Code review.
- Test execution.
- Pull request preparation.
- Development task tracking.

### Phase 2.3 – Evaluation

- Career evaluation benchmarks.
- Coding evaluation benchmarks.
- Specialist permissions.
- Tool execution validation.
- Regression testing.

### Acceptance Criteria

Igris can assist with job opportunities, career development, CV maintenance and software engineering projects.

External job applications and consequential repository changes require appropriate approval.

---

## MILESTONE 3 – Finance Agent

**Goal:** Implement personal financial intelligence.

### Phase 3.1 – Financial Tracking

- Income tracking.
- Expense categorisation.
- Transaction recording.
- Account balance tracking.
- Salary records.

### Phase 3.2 – Budget Management

- Budget management.
- Monthly balance sheet.
- Savings targets.
- Salary allocation.
- Financial summaries.

### Phase 3.3 – Reminders

- Financial reminders.
- Savings reminders.
- Budget evaluation.
- Monthly reports.
- Spending analysis.

### Phase 3.4 – Finance MCP

- Financial MCP tools.
- Ledger validation.
- Budget calculations.
- Approval requirements for transactions.

### Acceptance Criteria

Igris can maintain a reliable personal financial ledger and produce accurate financial reports.

Never initiate financial transfers autonomously.

---

## MILESTONE 4 – Memory, RAG and Persistent Infrastructure

**Goal:** Introduce long-term memory and persistent application infrastructure.

This milestone introduces the database and encryption infrastructure deliberately deferred from Milestone 0 and Milestone 1.

### Phase 4.1 – Database Infrastructure

- Configure PostgreSQL.
- Configure SQLAlchemy async.
- Configure Alembic migrations.
- Implement database schemas.
- Configure database backups.
- Implement persistence for application records.
- Integrate LangGraph checkpoint persistence.

### Phase 4.2 – Secure Credential Storage

- Implement `TOKEN_ENCRYPTION_KEY`.
- Implement authenticated encryption for OAuth refresh tokens.
- Implement token encryption and decryption.
- Implement key rotation.
- Implement recovery procedures.
- Migrate temporary OAuth credentials safely.
- Test token lifecycle and revocation.

Never lose existing OAuth credentials during migration.

### Phase 4.3 – Long-Term Memory

- User profile.
- Preferences.
- Conversation summaries.
- Project context.
- Historical decisions.
- Long-term facts.
- Memory update policies.

### Phase 4.4 – RAG

- Configure Qdrant.
- Configure embedding models.
- Implement document ingestion.
- Implement chunking.
- Implement vector indexing.
- Implement metadata filtering.
- Implement semantic retrieval.
- Implement hybrid search.
- Preserve source references.

Use LlamaIndex where appropriate for RAG orchestration.

### Phase 4.5 – Memory Evaluation

- Retrieval evaluation.
- Memory accuracy.
- Relevance scoring.
- Source attribution.
- Memory update validation.
- User-controlled memory operations.

### Acceptance Criteria

Igris can retrieve relevant personal context and documents across conversations, persist application data safely and manage encrypted credentials.

---

## MILESTONE 5 – WhatsApp Communication

**Goal:** Enable notifications and human approval through WhatsApp.

### Phase 5.1

- WhatsApp Business Platform integration.
- Notification service.
- Message templates.
- Delivery status.

### Phase 5.2

- Approval notifications.
- Approval responses.
- Rejection responses.
- Action status notifications.

### Phase 5.3

- Retry handling.
- Audit records.
- Message delivery monitoring.
- Approval expiry.

### Acceptance Criteria

Igris can notify the user and obtain explicit approval for supported consequential actions.

---

## MILESTONE 6 – Voice Assistant

**Goal:** Build natural speech-to-speech interaction.

### Phase 6.1 – Audio Input

- Microphone input.
- Speech activity detection.
- Streaming STT.
- LLM streaming.

### Phase 6.2 – Audio Output

- Streaming TTS.
- Audio playback.
- Barge-in handling.
- Interruption management.

### Phase 6.3 – Latency Optimisation

- End-of-turn detection.
- Streaming optimisation.
- Latency profiling.
- Voice conversation testing.

**Target:** Begin audible response approximately 1–1.5 seconds after the user finishes speaking under defined test conditions.

Measure actual end-of-speech-to-first-audio latency at p50, p90 and p95.

Do not claim the target has been achieved without measurements.

---

## MILESTONE 7 – Reliability and Hardening

**Goal:** Make Igris reliable for daily personal use.

### Phase 7.1 – Security

- Security review.
- Permission audit.
- OAuth lifecycle testing.
- Credential rotation.
- Data privacy review.

### Phase 7.2 – Agent Reliability

- Agent evaluation suite.
- Regression testing.
- Failure recovery.
- Checkpoint recovery.
- Approval workflow testing.

### Phase 7.3 – Performance

- Latency profiling.
- Resource monitoring.
- Concurrency testing.
- Logging and observability.
- Local resource optimisation.

### Phase 7.4 – Deployment

- Local deployment documentation.
- Backup and restore.
- Recovery procedures.
- User-controlled settings.
- Operational documentation.

### Acceptance Criteria

All critical integrations, approval flows, memory operations and agent workflows pass their defined reliability and security tests.

# 15. Development Workflow and Codex Rules

For every milestone and phase:

1. Inspect the repository.
2. Read AGENTS.md.
3. Select relevant skills automatically.
4. Review official documentation.
5. Verify installed package versions.
6. Produce an implementation plan.
7. Identify dependencies and risks.
8. Break implementation into small phases.
9. Implement one phase at a time.
10. Run unit tests.
11. Run integration tests.
12. Run security checks.
13. Update documentation.
14. Report completed work and remaining issues.

## Implementation Rules

- Do not silently skip phases.
- Do not mark a phase complete until its acceptance criteria pass.
- Do not implement future milestone functionality prematurely.
- Do not introduce unnecessary dependencies.
- Do not overwrite existing working configuration without justification.
- Do not invent API methods or package interfaces.
- Do not claim tests passed without executing them.
- Do not expose credentials in terminal output.
- Do not modify unrelated code.
- Keep changes small and reviewable.
- Prefer reusable services and typed contracts.
- Maintain compatibility with the existing project architecture.

## Milestone Scope Enforcement

The current active milestone is:

**Milestone 1 – Igris Supervisor and Personal Agent.**

Codex must not begin implementing Milestones 2–7 unless explicitly instructed.

PostgreSQL, Qdrant, persistent encrypted token storage and RAG are deferred until Milestone 4.

If a future feature requires deferred infrastructure, explain the dependency and propose a temporary safe alternative rather than silently implementing the future milestone.

---

# Final Engineering Principle

**Igris must be an assistant that takes reliable actions, not merely a chatbot that generates plausible answers.**

Every agent must be independently testable. Every tool must enforce its permissions. Every important result must be evaluated. Every consequential action must have an appropriate human approval boundary.

Build incrementally, measure reliability and never sacrifice security for autonomy.