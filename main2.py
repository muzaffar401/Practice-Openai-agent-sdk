from agents import Agent,Runner,set_default_openai_key,function_tool,output_guardrail,RunContextWrapper,GuardrailFunctionOutput,OutputGuardrailTripwireTriggered
from dotenv import load_dotenv
import os
import rich
from typing import Any
from pydantic import BaseModel

load_dotenv()

set_default_openai_key(os.getenv("OPENAI_API_KEY"))

class Output_Structure(BaseModel):
    is_president:bool
    reason:str


@output_guardrail
async def check_output(ctx:RunContextWrapper,agent:Agent,output:Any):

    runner = await Runner.run(
        agent,
        output,
        context=ctx,
    )

    return GuardrailFunctionOutput(
        output_info=runner.final_output,
        tripwire_triggered=runner.final_output.is_president
    )

output_guard_agent = Agent(
    name="Output Guard Agent",
    instructions="you are a output guard agent check if there is talking about president then return true",
    model="gpt-4o-mini",
    output_type=Output_Structure

)

agent = Agent(
    name="Triage Agent",
    instructions="you are a triage agent that will help the user with their problem",
    model="gpt-4o-mini",
    output_guardrails=[check_output]
)



try:
    runner = Runner.run_sync(
    starting_agent=agent,
    input="who is the president of the united states?"
    )
    rich.print(runner.final_output)
except OutputGuardrailTripwireTriggered as e:
    rich.print(e)






