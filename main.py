import streamlit as st
from typing import TypedDict,Annotated, List
from langgraph.graph import StateGraph,END
from langchain_core.messages import HumanMessage,AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables.graph import MermaidDrawMethod
from IPython.display import display,Image
from langchain_groq import ChatGroq

class PlannerState(TypedDict):
  messages:Annotated[List[HumanMessage | AIMessage],"the messages in the conversation"]
  city:str
  interests:List[str]
  itinerary:str


llm=ChatGroq(
    temperature=0,
    groq_api_key='',
    model_name="llama-3.3-70b-versatile"
)

itinerary_prompt=ChatPromptTemplate.from_messages([
    ("system","You are a helpful travel assistant. Create a day trip itinerary for {city} based on the user's interest: {interest}. Provide a brief, bulleted itinerary."),
    ("human","Create an itinerary for my day trip.")
])

def input_city(state: PlannerState) ->PlannerState:
  #print('Please enter the city you want to visit for your day trip')
  #user_message=input("Your Input")
  user_message=state['city']
  return {
      **state,
      "city": user_message,
      "messages":state.get('messages', []) + [HumanMessage(content=user_message)]
  }

def input_interest(state: PlannerState) ->PlannerState:
  #print(f'Please enter your interest for the trip to: {state["city"]} (comma-separated)')
  #user_message=input("Your Input")
  user_message=state['interests']
  return {
      **state,
      "interests": [interest.strip() for interest in user_message.split(",")],
      "messages":state.get('messages', []) + [HumanMessage(content=user_message)]
  }

def create_itinerary(state: PlannerState) ->PlannerState:
  print(f"Creating an itinerary for {state['city']} based on interests :{', '.join(state['interests'])}")
  response=llm.invoke(itinerary_prompt.format_messages(city=state["city"], interest =", ".join(state["interests"])))
  return {
      **state,
      "itinerary": response.content,
      "messages":state.get('messages', []) + [AIMessage(content=response.content)]
  }

workflow=StateGraph(PlannerState)

workflow.add_node("input_city",input_city)
workflow.add_node("input_interest",input_interest)
workflow.add_node("create_itinerary",create_itinerary)

workflow.set_entry_point("input_city")

workflow.add_edge("input_city","input_interest")
workflow.add_edge("input_interest","create_itinerary")
workflow.add_edge("create_itinerary",END)


app=workflow.compile()


st.title("Travel Planner - MultiAI Agent 🌍")
cinput=st.text_input('Enter the city you want to visit for your day trip')
iinput=st.text_input('Enter your interests for the trip (comma-separated)')

if cinput and iinput:
    initial_state={'city':cinput,'interests':iinput}
    final_state=app.invoke(initial_state)
    st.markdown(final_state['itinerary'])
