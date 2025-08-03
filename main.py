from agents import Agent, Runner, OpenAIChatCompletionsModel,RunContextWrapper,function_tool,set_tracing_disabled
from pydantic import BaseModel
from dataclasses import dataclass
from openai import AsyncOpenAI
from dotenv import load_dotenv
import os

load_dotenv()

set_tracing_disabled(disabled=True)

client = AsyncOpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

model = OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",
    openai_client=client
)

class Output(BaseModel):
    name:str
    age:int
    city:str

@dataclass
class User:
    name:str
    age:int
    city:str



@function_tool
def get_user_info(wrapper:RunContextWrapper[User]) -> Output:
    print(f"Tool called with user: {wrapper.context}")
    result = Output(name=wrapper.context.name,age=wrapper.context.age,city=wrapper.context.city)
    print(f"Tool returning: {result}")
    return result

user = User(name="John",age=20,city="New York")

main_agent = Agent[User](
    name="User agent",
    instructions="""You are a user agent. When asked about user information, you MUST use the get_user_info tool to retrieve the actual user data. 
    Do not make up or guess the user information. Always call get_user_info() to get the real user data from the context.""",
    model=model,
    tools=[get_user_info],
    output_type=Output,
)


runner = Runner.run_sync(
    starting_agent=main_agent,
    input="what is the user name?",
    context=user,
)
print("Final output:", runner.final_output)
