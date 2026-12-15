"""Attribute names from the OpenTelemetry GenAI semantic conventions.

Using the standard names means any OpenTelemetry backend (Jaeger, Grafana Tempo,
Honeycomb, ...) can read agent-tracer spans, and agent-tracer can read spans written by
other instrumentation libraries that follow the same conventions.

Spec: https://opentelemetry.io/docs/specs/semconv/gen-ai/
"""

# Operation
OPERATION = "gen_ai.operation.name"
PROVIDER = "gen_ai.provider.name"
CONVERSATION_ID = "gen_ai.conversation.id"
ERROR_TYPE = "error.type"

# Model and usage
REQUEST_MODEL = "gen_ai.request.model"
RESPONSE_MODEL = "gen_ai.response.model"
INPUT_TOKENS = "gen_ai.usage.input_tokens"
OUTPUT_TOKENS = "gen_ai.usage.output_tokens"

# Agents and tools
AGENT_NAME = "gen_ai.agent.name"
AGENT_ID = "gen_ai.agent.id"
TOOL_NAME = "gen_ai.tool.name"
TOOL_CALL_ID = "gen_ai.tool.call.id"
TOOL_ARGUMENTS = "gen_ai.tool.call.arguments"
TOOL_RESULT = "gen_ai.tool.call.result"

# Content (only recorded when content capture is turned on)
INPUT_MESSAGES = "gen_ai.input.messages"
OUTPUT_MESSAGES = "gen_ai.output.messages"

# Evaluation results, recorded as a span event
EVALUATION_EVENT = "gen_ai.evaluation.result"
EVALUATION_NAME = "gen_ai.evaluation.name"
EVALUATION_SCORE = "gen_ai.evaluation.score.value"
EVALUATION_LABEL = "gen_ai.evaluation.score.label"
EVALUATION_EXPLANATION = "gen_ai.evaluation.explanation"

# Well-known values of gen_ai.operation.name
OP_CHAT = "chat"
OP_TEXT_COMPLETION = "text_completion"
OP_EMBEDDINGS = "embeddings"
OP_AGENT = "invoke_agent"
OP_TOOL = "execute_tool"

# agent-tracer-specific attributes (not part of the spec, so they get our own namespace)
RUN_NAME = "agent_tracer.run.name"
COST_USD = "agent_tracer.cost_usd"
EVAL_CASE_ID = "agent_tracer.eval.case_id"
EVAL_TARGET_TRACE = "agent_tracer.eval.target_trace_id"
EVAL_CLAIMS = "agent_tracer.eval.claims"
