from dotenv import load_dotenv
import os
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain.agents import create_tool_calling_agent, AgentExecutor
from tools import search_tool,wiki_tool

# Load environment variables from .env
load_dotenv()

# Define structured output model
class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: str
    tools_used: list[str]

# Choose which provider you want: "openai", "anthropic", or "gemini"
provider = "gemini"

if provider == "openai":
    llm = ChatOpenAI(
        model="gpt-4o-mini", 
        api_key=os.getenv("OPENAI_API_KEY")
    )

elif provider == "anthropic":
    llm = ChatAnthropic(
        model="claude-3-5-sonnet-20241022", 
        api_key=os.getenv("ANTHROPIC_API_KEY")
    )

elif provider == "gemini":
    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        google_api_key=os.getenv("GOOGLE_API_KEY")
    )

else:
    raise ValueError("Invalid provider selected!")

# Output parser
parser = PydanticOutputParser(pydantic_object=ResearchResponse)

# Prompt template
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            You are a research assistant that will help generate a research paper.
            Answer the user query and use necessary tools. 
            Wrap the output in this format and provide no other text:\n{format_instructions}
            """,
        ),
        ("placeholder", "{chat_history}"),
        ("human", "{query}"),
        ("placeholder", "{agent_scratchpad}"),
    ]
).partial(format_instructions=parser.get_format_instructions())

# Tools
tools = [search_tool,wiki_tool]

# Create agent
agent = create_tool_calling_agent(
    llm=llm,
    prompt=prompt,
    tools=tools
)

agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

# Run query
query = input("How can I help you? ")
raw_response = agent_executor.invoke({"query": query})

print("\nRaw Response:", raw_response)

# Try structured parsing
try:
    structured_response = parser.parse(raw_response.get("output"))
    print("\nStructured Response:", structured_response)
    print("Topic:", structured_response.topic)
except Exception as e:
    print("Error parsing response:", e)
