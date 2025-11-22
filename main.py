from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers  import PydanticOutputParser
try:
    # Newer examples use `create_tool_calling_agent` / `AgentExecutor`.
    # Try to import them first for compatibility with example code.
    from langchain.agents import create_tool_calling_agent, AgentExecutor  # type: ignore
except Exception:
    # Fallback for installed LangChain versions that expose `create_agent`.
    from langchain.agents import create_agent
from tools import search_tool, wiki_tool, save_tool


load_dotenv()  # Load environment variables from .env file

class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: list[str]
    tools_used: list[str]   

llm = ChatOpenAI(model_name="gpt-4", temperature=0) 

parser = PydanticOutputParser(pydantic_object=ResearchResponse)

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            You are a research assistant that will help generate a research paper.
            Answer the user query and use neccessary tools. 
            Wrap the output in this format and provide no other text\n{format_instructions}
            """,
        ),
        ("placeholder", "{chat_history}"),
        ("human", "{query}"),
        ("placeholder", "{agent_scratchpad}"),
    ]
).partial(format_instructions=parser.get_format_instructions())

tools = [search_tool, wiki_tool, save_tool]

if "create_tool_calling_agent" in globals():
    # If the helper API is available, use it.
    agent = create_tool_calling_agent(
        llm=llm,
        prompt=prompt,
        tools=tools,
    )

    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
    query = input("What can i help you research? ")
    raw_response = agent_executor.invoke({"query": query})

    try:
        structured_response = parser.parse(raw_response.get("output")[0]["text"])
        print(structured_response)
    except Exception as e:
        print("Error parsing response", e, "Raw Response - ", raw_response)
else:
    # Fallback: compile an agent graph and run it using `create_agent`.
    # Use lightweight callable wrappers (if available) to avoid introspection
    # issues caused by third-party tool type hints.
    try:
        from tools import search_callable, wiki_callable, save_callable
        callable_tools = [search_callable, wiki_callable, save_callable]
    except Exception:
        callable_tools = []

    agent_graph = create_agent(model=llm, tools=callable_tools, response_format=ResearchResponse)

    user_query = input("What can i help you research? ")
    messages = prompt.format_messages(query=user_query, chat_history=[], agent_scratchpad=[])
    inputs = {"messages": messages}

    try:
        # Try a synchronous run
        result = agent_graph.run(inputs)
        print(result)
    except Exception:
        # Fall back to streaming output if run() is not supported
        for chunk in agent_graph.stream(inputs, stream_mode="updates"):
            print(chunk)