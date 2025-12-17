"""
LLM模型模块 - Qwen2.5-7B本地加载
"""
import os
import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import torch

# 设置离线模式
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

logger = logging.getLogger(__name__)


@dataclass
class LLMResponse:
    """LLM响应"""
    content: str
    tool_calls: Optional[List[Dict]] = None
    
    def has_tool_calls(self) -> bool:
        return self.tool_calls is not None and len(self.tool_calls) > 0


class Qwen25Model:
    """Qwen2.5-7B模型封装"""
    
    def __init__(
        self,
        model_name: str = "/share/home/202520143336/.cache/modelscope/Qwen/Qwen2.5-7B-Instruct",
        device: str = "cuda",
        torch_dtype: str = "float16",
        max_new_tokens: int = 1024,
        temperature: float = 0.3
    ):
        self.model_name = model_name
        self.device = device
        self.torch_dtype = getattr(torch, torch_dtype)
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        
        self.model = None
        self.tokenizer = None
        self.tools = []
        
        self._load_model()
    
    def _load_model(self):
        """从本地路径加载模型"""
        logger.info(f"加载LLM模型: {self.model_name}")
        
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            
            # 直接从本地路径加载，不尝试下载
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                trust_remote_code=True,
                local_files_only=True  # 强制使用本地文件
            )
            
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=self.torch_dtype,
                device_map="auto",
                trust_remote_code=True,
                local_files_only=True  # 强制使用本地文件
            )
            
            logger.info("LLM模型加载成功")
            
        except Exception as e:
            logger.error(f"LLM模型加载失败: {e}")
            raise
    
    def register_tools(self, tools: List[Dict[str, Any]]) -> None:
        """注册工具"""
        self.tools = tools
        logger.info(f"注册了 {len(tools)} 个工具")
    
    def generate(
        self,
        messages: List[Dict[str, str]],
        tools: Optional[List[Dict]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None
    ) -> LLMResponse:
        """生成响应"""
        temperature = temperature or self.temperature
        max_tokens = max_tokens or self.max_new_tokens
        
        # 构建输入
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        inputs = self.tokenizer([text], return_tensors="pt").to(self.device)
        
        # 生成
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature,
                do_sample=temperature > 0,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        # 解码
        generated_ids = outputs[0][inputs.input_ids.shape[1]:]
        response_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        
        # 解析工具调用
        tool_calls = self._parse_tool_calls(response_text) if tools else None
        
        return LLMResponse(
            content=response_text,
            tool_calls=tool_calls
        )
    
    def _parse_tool_calls(self, text: str) -> Optional[List[Dict]]:
        """解析工具调用（简化版）"""
        import json
        import re
        
        # 尝试匹配JSON格式的工具调用
        pattern = r'\{[^{}]*"name"\s*:\s*"search_documents"[^{}]*\}'
        matches = re.findall(pattern, text, re.DOTALL)
        
        tool_calls = []
        for match in matches:
            try:
                call = json.loads(match)
                tool_calls.append({
                    'function': {
                        'name': call.get('name', 'search_documents'),
                        'arguments': json.dumps(call.get('arguments', call))
                    }
                })
            except:
                pass
        
        return tool_calls if tool_calls else None


def create_llm_model(config: Dict[str, Any]) -> Qwen25Model:
    """创建LLM模型实例"""
    llm_config = config.get('models', {}).get('llm', {})
    
    return Qwen25Model(
        model_name=llm_config.get('name', '/share/home/202520143336/.cache/modelscope/Qwen/Qwen2.5-7B-Instruct'),
        device=llm_config.get('device', 'cuda'),
        torch_dtype=llm_config.get('torch_dtype', 'float16'),
        max_new_tokens=llm_config.get('max_new_tokens', 1024),
        temperature=llm_config.get('temperature', 0.3)
    )
