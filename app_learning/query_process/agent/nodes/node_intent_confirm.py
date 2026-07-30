from __future__ import annotations

from app_learning.query_process.agent.state import QueryGraphState
from app_learning.llm.llm_utils import get_llm_client
from app_learning.repositories.es import es_repository

def node_intent_confirm(state: QueryGraphState) -> dict:
    """
        节点功能：确认用户问题的目的。
        # 核心目标： 1. 提取【query_key_terms 问题中的法律相关词汇】 （大模型从历史对话 + 本次提问 提取  -》 query_key_terms -> ES 中搜索 ->  打分 是否与法律问题相关
                   2. 利用模型重写用户的问题（1. 从用户问题中提取出 法律条款 law_clause_from_query， 2. 对用户问题进行重新 query_prompt + law_clause_from_query），确保后续查询召回率更高！！！
        # 核心参数： state['original_query' -> 用户的原问题 ]  ||  session_id
        # 响应数据： query_key_terms: List[str]  # 提取出的法律相关词汇
        #          rewritten_query: str  # 改写后的问题
        #          history: list  # 历史对话记录
        #          answer : 可选的答案
            1. 获取历史条件记录（作为依据）
            2. 保存当前次的聊天记录
            3. 利用模型llm -> 1. 提取query_key_terms  2.重写提问内容
            4. 进行query_key_terms的ES数据库查询
            5. 对query_key_terms结果进行打分分类处理 A 继续进行查询数据库 B 用户描述不清楚，无法判断问题目的，复述问题，让用户补充问题细节！ C不是法律问题，进行闲聊模式 走输出节点
            7. 补充state状态 query_key_terms rewritten_query  history
        """






    return {}
