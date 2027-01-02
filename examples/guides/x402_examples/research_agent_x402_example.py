from dotenv import load_dotenv
from fastapi import FastAPI
from swarms_tools import exa_search

from swarms import Agent
from x402 import x402ResourceServer
from x402.extensions.bazaar import (
    OutputConfig,
    declare_discovery_extension,
)
from x402.http import (
    HTTPFacilitatorClient,
    PaymentOption,
    RouteConfig,
)
from x402.http.middleware.fastapi import PaymentMiddlewareASGI
from x402.mechanisms.evm.exact import ExactEvmServerScheme

# Load environment variables
load_dotenv()

app = FastAPI(title="Research Agent API")

# Initialize the research agent
research_agent = Agent(
    agent_name="Research-Agent",
    system_prompt="You are an expert research analyst. Conduct thorough research on the given topic and provide comprehensive, well-structured insights with citations.",
    model_name="gpt-5.4",
    max_loops=1,
    tools=[exa_search],
)


# Apply x402 payment middleware to the research endpoint
server = x402ResourceServer(HTTPFacilitatorClient())
server.register("eip155:84532", ExactEvmServerScheme())

app.add_middleware(
    PaymentMiddlewareASGI,
    server=server,
    routes={
        "GET /research": RouteConfig(
            accepts=PaymentOption(
                scheme="exact",
                price="$0.01",
                pay_to="0xYourWalletAddressHere",
                network="eip155:84532",  # Base Sepolia
            ),
            description="AI-powered research agent that conducts comprehensive research on any topic",
            extensions=declare_discovery_extension(
                input={"query": "quantum computing"},
                input_schema={
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Research topic or question",
                        }
                    },
                    "required": ["query"],
                },
                output=OutputConfig(
                    example={"research": "..."},
                    schema={
                        "type": "object",
                        "properties": {
                            "research": {
                                "type": "string",
                                "description": "Comprehensive research results",
                            }
                        },
                    },
                ),
            ),
        )
    },
)


@app.get("/research")
async def conduct_research(query: str):
    """
    Conduct research on a given topic using the research agent.

    Args:
        query: The research topic or question

    Returns:
        Research results from the agent
    """
    result = research_agent.run(query)
    return {"research": result}


@app.get("/")
async def root():
    """Health check endpoint (free, no payment required)"""
    return {
        "message": "Research Agent API with x402 payments",
        "endpoints": {
            "/research": "Paid endpoint - $0.01 per request",
        },
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
