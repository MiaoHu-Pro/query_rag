
# 6个接口  健康状态 返回页面  发起提问   sse长连接  查看历史对话  清空历史对话
from pathlib import Path
import uuid
import uvicorn
from fastapi import FastAPI, BackgroundTasks, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.middleware.cors import CORSMiddleware
from app_learning.core.logger import logger
from app_learning.query_process.agent.state import create_query_default_state
from app_learning.utils.path_util import PROJECT_ROOT

from app_learning.utils.task_utils import *
from app_learning.utils.sse_utils import create_sse_queue, SSEEvent, sse_generator
from app_learning.clients.mongo_utils import get_recent_messages, clear_history
from app_learning.query_process.agent.query_main_graph import query_app


# 定义fastapi对象
app = FastAPI(title="Legal Complance", description="Legal Complance Assistant")

# 跨域配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 健康状态
@app.get("/health")
async def health():
    logger.info(f"触发后台检测检查接口，数据一切正常！！")
    return {"status": "ok"}


# 返回chat.html
@app.get("/chat.html")
async def chat_html():
    # 查找chat.html页面的地址
    chat_html_path  = PROJECT_ROOT / 'rag_quey_frontend' / 'templates' / 'legal-compliance.html'
    if not chat_html_path.exists():
        raise HTTPException(status_code=404, detail="chat.html文件不存在")
    return FileResponse(chat_html_path)


# 发起提问接口
# Object of the receiving parameter from front end
class QueryRequest(BaseModel):
    query: str = Field(..., title="The query content must be passed on.")
    session_id:str = Field(None, title="Session ID: It is not mandatory to pass this parameter; the backend will generate a unique UUID automatically.")
    is_stream:bool = Field(False, title="Whether to return results in a streaming manner")


async def run_query_graph(query: str, session_id: str, is_stream: bool):
    # 一会回调用 main_graph执行
    # 本次任务开启了！ is_stream = True 把结果加入到队列，sse可以取到
    update_task_status(session_id, "processing", is_stream)

    state = create_query_default_state(
        session_id=session_id,
        original_query=query,
        is_stream=is_stream
    )
    try:
        await query_app.ainvoke(state)
        # 本次任务开启了！ is_stream = True 把结果加入到队列，sse可以取到
        update_task_status(session_id, "completed", is_stream)
    except Exception as e:
        logger.exception(f"---session_id = {session_id},查询流程出现异常！！{str(e)}")
        # 修改 event = process
        update_task_status(session_id, "failed", is_stream)
        # 推送指定类型的事件
        push_to_session(session_id, SSEEvent.ERROR, {"error": str(e)})


@app.post("/query")  # client -》 send a query -》 Langgraph is started to process -》 search result -》 return result!
async def query(request: QueryRequest, background_tasks: BackgroundTasks):
    """
    :param request:
    :param background_tasks: 异步执行函数  is_stream = True
    :return:
    """


    query = request.query
    session_id = request.session_id or str(uuid.uuid4())
    is_stream = request.is_stream
    # 判断是不是流式处理 （异步 -》 先返回一个结果 开始处理 | 后台运行图，结果向前端推送）
    if is_stream:
        # 只要开启流式处理，我们业务中就是将数据，插入到队列中！ {session_id , queue [update_task_state , add_running_task,add_done_list]}
        # 创建当前session_id对应的队列 =》 _session_stream
        # 每个session_id, 对应一个queue, 用来存储每个函数处理的过程记录
        create_sse_queue(session_id)
        # 异步执行  立即返回结果前端 || 中间的过程 sse 一点一点推送给前端
        background_tasks.add_task(run_query_graph, query, session_id, is_stream)

        logger.info(f"For query:{query}, Asynchronous and streaming processing have been enabled!")
        return {
            "session_id": session_id,
            "message": "本次查询处理中...."
        }
    else:
        # 同步执行
        await run_query_graph(query, session_id, is_stream)
        # 获取最后一个节点插入的结果！ node_answer_output (answer)
        answer = get_task_result(session_id,"answer")  # task_utils 封装的一个存储会话结果函数
        # 返回对应的json数据即可
        logger.info(f"query:{query}开启同步处理！处理结果为：{answer}!")
        return {
            "answer": answer,
            "session_id": session_id,
            "message": "本次查询处理完毕！",
            "done_list": []
        }


@app.get("/stream/{session_id}")
async def stream(session_id: str,request:Request):
    """
    :param session_id:
    :param request: 前端的原生请求对象，可以判断是否断开连接！！
    :return:
    """
    logger.info(f"session_id = {session_id}客户端，已经和后台建立了长连接！")
    return StreamingResponse(
        sse_generator(session_id,request),
        media_type="text/event-stream"
    )


@app.get("/history/{session_id}")
async def history(session_id: str,limit: int = 10):
    """
    :param session_id:
    :param limit: 切割的数量
    :return:
    """
    # 获取历史对话
    chats = await get_recent_messages(session_id, limit)
    # chat mongodb _id -> ObjectId -> 不能直接序列化 json
    # items = []
    # for chat in chats:
    #     items.append(chat)
    logger.info(f"查询历史对话，session_id = {session_id}成功！查询数据为：{chats}")
    return {
        "session_id":session_id,
        "items": chats
    }

@app.delete("/history/{session_id}")
async def delete_history(session_id: str):
    """
    :param session_id:
    :return:
    """
    # 删除历史对话
    delete_count = await clear_history(session_id)
    logger.info(f"删除历史对话，session_id = {session_id}成功,删除数量：{delete_count}！")
    return {
        "deleted_count":delete_count,
        "message": f"{session_id}聊天记录删除成功！"
    }


if __name__ == '__main__':
    uvicorn.run(app, host="127.0.0.1", port=8005)
