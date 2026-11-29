import sys
import asyncio
import streamlit as st
import json
from openai.types.responses import ResponseTextDeltaEvent
from openai import AsyncOpenAI
from agents import Agent, Runner, OpenAIResponsesModel
from agents.mcp import MCPServerStdio
from dotenv import load_dotenv
load_dotenv()
# Windows 호환성
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())

# MCP 서버 설정
async def setup_mcp_servers():
    servers = []
    
    # mcp.json 파일에서 설정 읽기
    with open('mcp.json', 'r') as f:
        config = json.load(f)
    
    # 구성된 MCP 서버들을 순회
    for server_name, server_config in config.get('mcpServers', {}).items():
        mcp_server = MCPServerStdio(
            params={
                "command": server_config.get("command"),
                "args": server_config.get("args", [])
            },
            cache_tools_list=True
        )
        await mcp_server.connect()
        servers.append(mcp_server)

    return servers


# 에이전트 설정
async def setup_agent():
    # 서버가 이미 존재하는지 확인하고, 없으면 생성
    mcp_servers = await setup_mcp_servers()

    # asyncio.run()마다 이벤트 루프가 새로 만들어지므로,
    # OpenAI 클라이언트도 매번 새로 만들어야 "Event loop is closed" 오류가 나지 않음
    openai_client = AsyncOpenAI()

    agent = Agent(
        name="Assistant",
        instructions="너는 유튜브 컨텐츠 분석을 도와주는 에이전트야",
        model=OpenAIResponsesModel(model="gpt-4o-mini", openai_client=openai_client),
        mcp_servers=mcp_servers
    )
    return agent, mcp_servers, openai_client


# 메시지 처리
async def process_user_message():
    agent, mcp_servers, openai_client = await setup_agent()
    messages = st.session_state.chat_history

    try:
        result = Runner.run_streamed(agent, input=messages)

        response_text = ""
        placeholder = st.empty()

        async for event in result.stream_events():
            # LLM 응답 토큰 스트리밍
            if event.type == "raw_response_event" and isinstance(event.data, ResponseTextDeltaEvent):
                response_text += event.data.delta or ""
                with placeholder.container():
                    with st.chat_message("assistant"):
                        st.markdown(response_text)

            # 도구 이벤트와 메시지 완료 처리
            elif event.type == "run_item_stream_event":
                item = event.item

                if item.type == "tool_call_item":
                    tool_name = item.raw_item.name
                    st.toast(f"🛠 도구 활용: `{tool_name}`")

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": response_text
        })
    finally:
        # 이벤트 루프가 닫히기 전에 OpenAI 클라이언트와 MCP 서버를 정리
        # (오류가 나도 반드시 실행되도록 finally에 둠)
        await openai_client.close()
        for server in mcp_servers:
            await server.cleanup()

# Streamlit UI 메인
def main():
    st.set_page_config(page_title="아이들 에이전트", page_icon="🎥")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # st.title("🎥 유튜브 컨텐츠 에이전트")
    # st.caption("유튜브 컨텐츠 제작, 아이디어, 트렌드에 대해 물어보세요!")
    st.title("🎥 [POC] MCP - 아이들 에이전트")
    st.caption("영상 검색, 영상 요약, 채널 분석까지!")

    for m in st.session_state.chat_history:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    # 사용자 입력 처리
    user_input = st.chat_input("대화를 해주세요")
    if user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        # 비동기 응답 처리
        asyncio.run(process_user_message())
        

if __name__ == "__main__":
    main()
