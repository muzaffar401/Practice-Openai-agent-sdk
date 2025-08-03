from dotenv import load_dotenv
import os
from agents import Agent, Runner, set_default_openai_key,handoff,RunContextWrapper,function_tool
import asyncio
from pydantic import BaseModel
import rich
from agents import RunHooks



class User_info(BaseModel):
    u_name:str
    u_email:str
    is_pro_user:bool

class Hooks(RunHooks):
    
    async def on_agent_start(self, ctx: RunContextWrapper[User_info], agent: Agent[User_info]):
        rich.print(f"Agent {agent.name} started")

    async def on_agent_end(self, ctx: RunContextWrapper[User_info], agent: Agent[User_info], output: str):
        rich.print(f"Agent {agent.name} ended with output: {output}")




load_dotenv()   
api_key = os.environ.get("OPENAI_API_KEY")
set_default_openai_key(api_key)
openai_model = "gpt-4o-mini"



def dynamic_instructions(ctx:RunContextWrapper[User_info],agent:Agent[User_info]):
   return f"""You are a {agent.name} agent.
User's name is {ctx.context.u_name}.
User is a {'Pro' if ctx.context.is_pro_user else 'Free'} user.
Greet them and confirm their pro status clearly."""





triage_agent = Agent[User_info](
    name="Triage Agent",
    instructions=dynamic_instructions,
    model=openai_model,
    
)

user_info = User_info(u_name="haseeb",u_email="haseeb@gmail.com",is_pro_user=False)
start_hooks = Hooks()

async def main():
    result = await Runner.run(
        starting_agent=triage_agent,
        input="Hy",
        context=user_info,
        hooks=start_hooks
    )

    rich.print(result.final_output)
            
if __name__ == "__main__":
    asyncio.run(main())