"""Send traces to the agent-tracer API with the standard OpenTelemetry OTLP exporter.

    agent-tracer serve                   # terminal 1
    python examples/send_over_otlp.py    # terminal 2
    agent-tracer runs                    # the run arrived through the API

Nothing on the wire is specific to agent-tracer: any OpenTelemetry SDK (Python,
JavaScript, Go, ...) pointed at http://localhost:4318/v1/traces works the same way.

Needs: pip install "agent-tracer[otlp]"
"""

import os

from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from quickstart import research

import agent_tracer

endpoint = os.environ.get("AGENT_TRACER_ENDPOINT", "http://localhost:4318/v1/traces")

# No local database: spans only go over the network, like an agent running in another container.
agent_tracer.init(
    None, service_name="remote-research-assistant", exporters=[OTLPSpanExporter(endpoint=endpoint)]
)
trace_id = research("How should I trace a multi-agent LLM system?")
agent_tracer.shutdown()
print(f"Sent run {trace_id[:12]} to {endpoint}")
