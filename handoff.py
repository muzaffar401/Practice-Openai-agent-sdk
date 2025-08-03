from dotenv import load_dotenv
import os
from agents import Agent, Runner, set_default_openai_key,handoff,RunContextWrapper
import asyncio
from pydantic import BaseModel




load_dotenv()   
api_key = os.environ.get("OPENAI_API_KEY")
set_default_openai_key(api_key)
openai_model = "gpt-4o-mini"

class Billing_Input(BaseModel):
    reason:str

class Refund_Input(BaseModel):
    reason:str


def refund_handoff(ctx:RunContextWrapper,input:Refund_Input):
    print(f"refund handoff called with input: {input}")

def billing_handoff(ctx:RunContextWrapper,input:Billing_Input):
    print(f"billing handoff called with input: {input}")


billing_agent = Agent(
    name="Billing Agent",
    instructions='''
    you are a billing agent.
    you are given a reason for billing the user.
    you are to bill the user for the reason.
    ''',
    model=openai_model,
    handoff_description="use this agent to bill the user"
)

bill_handoff = handoff(billing_agent,on_handoff=billing_handoff,input_type=Billing_Input)


refund_agent = Agent(
    name="Refund Agent",
    instructions='''
    you are a refund agent.
    you are given a reason for refunding the user.
    you are to refund the user for the reason.
    ''',
    model=openai_model,
    handoff_description="use this agent to refund the user"
)

triage_agent = Agent(
    name="Triage Agent",
    instructions='''
    you are a triage agent.
    if user is asking for a refund, handoff to the refund agent.
    if user is asking for a bill, handoff to the billing agent.
    ''',
    model=openai_model,
    handoffs=[bill_handoff,handoff(refund_agent,on_handoff=refund_handoff,input_type=Refund_Input)]
)



async def main():
    result = await Runner.run(
        starting_agent=triage_agent,
        input="i want to pay my bill for the month of july",
    )

    print(result.final_output)
            
if __name__ == "__main__":
    asyncio.run(main())