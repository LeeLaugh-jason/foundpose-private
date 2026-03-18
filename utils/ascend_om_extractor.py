# utils/ascend_om_extractor.py
import os
from typing import Dict, Any, Optional, Tuple

import numpy as np
import torch

import acl


def _check_ret(ret: int, msg: str):
    if ret != 0:
        raise RuntimeError(f"{msg} failed, ret={ret}")

def _malloc_policy_normal_only():
    # 某些 pyACL 版本没有导出 ACL_MEM_MALLOC_NORMAL_ONLY 常量
    return getattr(acl, "ACL_MEM_MALLOC_NORMAL_ONLY", 2)

def _malloc_policy_normal_only():
    # 文档中 ACL_MEM_MALLOC_NORMAL_ONLY = 2
    return getattr(acl, "ACL_MEM_MALLOC_NORMAL_ONLY", 2)


def _memcpy_host_to_device():
    # 文档中 ACL_MEMCPY_HOST_TO_DEVICE = 1
    return getattr(acl, "ACL_MEMCPY_HOST_TO_DEVICE", 1)


def _memcpy_device_to_host():
    # 文档中 ACL_MEMCPY_DEVICE_TO_HOST = 2
    return getattr(acl, "ACL_MEMCPY_DEVICE_TO_HOST", 2)

class AscendOMFeatureExtractor:
    """
    用 OM + pyACL 替代 FoundPose 原来的 DinoFeatureExtractor。
    对外接口保持一致：__call__ 返回 {"feature_maps": torch.Tensor}
    """

    def __init__(
        self,
        model_name: str,
        om_path: Optional[str],
        device_id: int = 0,
        input_shape: Tuple[int, int, int, int] = (1, 3, 420, 420),
        output_shape: Tuple[int, int, int, int] = (1, 1024, 30, 30),
        output_dtype=np.float32,
    ):
        self.model_name = model_name
        self.om_path = om_path
        self.device_id = device_id
        self.input_shape = input_shape
        self.output_shape = output_shape
        self.output_dtype = output_dtype

        if not self.om_path or not os.path.isfile(self.om_path):
            raise FileNotFoundError(f"OM file not found: {self.om_path}")

        self.model_id = None
        self.model_desc = None
        self.context = None

        self.input_dataset = None
        self.output_dataset = None
        self.input_buffer = None
        self.output_buffer = None

        self.input_dev = None
        self.output_dev = None

        self.input_nbytes = int(np.prod(self.input_shape) * np.dtype(np.float32).itemsize)
        self.output_nbytes = int(np.prod(self.output_shape) * np.dtype(self.output_dtype).itemsize)

        self._init_acl()
        self._load_model()
        self._prepare_io()

    def _init_acl(self):
        ret = acl.init()
        _check_ret(ret, "acl.init")

        ret = acl.rt.set_device(self.device_id)
        _check_ret(ret, "acl.rt.set_device")

        self.context, ret = acl.rt.create_context(self.device_id)
        _check_ret(ret, "acl.rt.create_context")

    def _load_model(self):
        # 1) 加载 OM
        self.model_id, ret = acl.mdl.load_from_file(self.om_path)
        _check_ret(ret, "acl.mdl.load_from_file")

        # 2) 读取模型描述
        self.model_desc = acl.mdl.create_desc()
        ret = acl.mdl.get_desc(self.model_desc, self.model_id)
        _check_ret(ret, "acl.mdl.get_desc")

        # 3) 校验输入输出大小
        input_size = acl.mdl.get_input_size_by_index(self.model_desc, 0)
        output_size = acl.mdl.get_output_size_by_index(self.model_desc, 0)

         # 新增：读取真实输出信息
        self.output_dims, ret = acl.mdl.get_output_dims(self.model_desc, 0)
        _check_ret(ret, "acl.mdl.get_output_dims")

        self.output_dtype_id = acl.mdl.get_output_data_type(self.model_desc, 0)
        self.output_format_id = acl.mdl.get_output_format(self.model_desc, 0)

        print("OM input size:", input_size)
        print("OM output size:", output_size)
        print("Expected input bytes:", self.input_nbytes)
        print("Expected output bytes:", self.output_nbytes)
        print("[DEBUG] output_dims:", self.output_dims)
        print("[DEBUG] output_dtype_id:", self.output_dtype_id)
        print("[DEBUG] output_format_id:", self.output_format_id)

        if input_size != self.input_nbytes:
            raise RuntimeError(
                f"OM input size mismatch: model={input_size}, expected={self.input_nbytes}"
            )
        if output_size != self.output_nbytes:
            raise RuntimeError(
                f"OM output size mismatch: model={output_size}, expected={self.output_nbytes}"
            )

    def _prepare_io(self):
        # 申请 device 输入/输出内存
        # self.input_dev, ret = acl.rt.malloc(self.input_nbytes, acl.ACL_MEM_MALLOC_NORMAL_ONLY)
        # _check_ret(ret, "acl.rt.malloc(input)")

        # self.output_dev, ret = acl.rt.malloc(self.output_nbytes, acl.ACL_MEM_MALLOC_NORMAL_ONLY)
        # _check_ret(ret, "acl.rt.malloc(output)")

        policy = _malloc_policy_normal_only()

        self.input_dev, ret = acl.rt.malloc(self.input_nbytes, policy)
        _check_ret(ret, "acl.rt.malloc(input)")

        self.output_dev, ret = acl.rt.malloc(self.output_nbytes, policy)
        _check_ret(ret, "acl.rt.malloc(output)")

        # 创建 dataset
        self.input_dataset = acl.mdl.create_dataset()
        self.output_dataset = acl.mdl.create_dataset()

        # 输入 buffer
        self.input_buffer = acl.create_data_buffer(self.input_dev, self.input_nbytes)
        self.input_dataset, ret = acl.mdl.add_dataset_buffer(self.input_dataset, self.input_buffer)
        _check_ret(ret, "acl.mdl.add_dataset_buffer(input)")

        # 输出 buffer
        self.output_buffer = acl.create_data_buffer(self.output_dev, self.output_nbytes)
        self.output_dataset, ret = acl.mdl.add_dataset_buffer(self.output_dataset, self.output_buffer)
        _check_ret(ret, "acl.mdl.add_dataset_buffer(output)")

    def to(self, device: str):
        # 为兼容 FoundPose 现有调用，空实现即可
        return self

    def eval(self):
        return self

    def __call__(self, images_bchw: torch.Tensor) -> Dict[str, Any]:
        if not isinstance(images_bchw, torch.Tensor):
            raise TypeError(f"images_bchw must be torch.Tensor, got {type(images_bchw)}")

        if tuple(images_bchw.shape) != self.input_shape:
            raise ValueError(
                f"input shape mismatch: got {tuple(images_bchw.shape)}, expected {self.input_shape}"
            )

        # 1) 转 CPU numpy
        x_np = images_bchw.detach().cpu().numpy().astype(np.float32)
        x_np = np.ascontiguousarray(x_np)

        if x_np.nbytes != self.input_nbytes:
            raise RuntimeError(f"input bytes mismatch: {x_np.nbytes} vs {self.input_nbytes}")

        # 2) Host -> Device
        x_bytes = x_np.tobytes()
        x_ptr = acl.util.bytes_to_ptr(x_bytes)
        # ret = acl.rt.memcpy(
        #     self.input_dev,
        #     self.input_nbytes,
        #     x_ptr,
        #     self.input_nbytes,
        #     acl.ACL_MEMCPY_HOST_TO_DEVICE,
        # )
        # _check_ret(ret, "acl.rt.memcpy(H2D)")

        ret = acl.rt.memcpy(
            self.input_dev,
            self.input_nbytes,
            x_ptr,
            self.input_nbytes,
            _memcpy_host_to_device(),
        )
        _check_ret(ret, "acl.rt.memcpy(H2D)")

        ret = acl.rt.memset(self.output_dev, self.output_nbytes, 0, self.output_nbytes)
        _check_ret(ret, "acl.rt.memset(output_dev)")    

        # 3) 执行模型
        ret = acl.mdl.execute(self.model_id, self.input_dataset, self.output_dataset)
        _check_ret(ret, "acl.mdl.execute")

        # 4) Device -> Host
        host_ptr, ret = acl.rt.malloc_host(self.output_nbytes)
        _check_ret(ret, "acl.rt.malloc_host(output)")

        try:
            # ret = acl.rt.memcpy(
            #     host_ptr,
            #     self.output_nbytes,
            #     self.output_dev,
            #     self.output_nbytes,
            #     acl.ACL_MEMCPY_DEVICE_TO_HOST,
            # )
            # _check_ret(ret, "acl.rt.memcpy(D2H)")

            ret = acl.rt.memcpy(
                self.input_dev,
                self.input_nbytes,
                x_ptr,
                self.input_nbytes,
                _memcpy_host_to_device(),
            )
            _check_ret(ret, "acl.rt.memcpy(H2D)")

            out_bytes = acl.util.ptr_to_bytes(host_ptr, self.output_nbytes)
            raw = np.frombuffer(out_bytes, dtype=self.output_dtype).copy()

            print("[DEBUG] output_nbytes:", self.output_nbytes)
            print("[DEBUG] raw.shape:", raw.shape)
            print("[DEBUG] raw first 20:", raw[:20])
            print(
                "[DEBUG] raw stats:",
                "min=", raw.min(),
                "max=", raw.max(),
                "mean=", raw.mean(),
                "std=", raw.std(),
            )
            # out_np = raw.reshape(self.output_shape)
            dims = tuple(self.output_dims["dims"])
            print("[DEBUG] reshape dims from model:", dims)

            if dims == (1, 1024, 30, 30):
                out_np = raw.reshape(dims)
            elif dims == (1, 30, 30, 1024):
                # 如果模型真实输出是 NHWC，就转回 NCHW 给 FoundPose
                out_np = raw.reshape(dims).transpose(0, 3, 1, 2)
            else:
                raise RuntimeError(f"Unexpected output dims from model: {dims}")



        finally:
            ret = acl.rt.free_host(host_ptr)
            _check_ret(ret, "acl.rt.free_host(output)")

        # # 回 torch，供 FoundPose 后续逻辑继续使用
        # feature_maps = torch.from_numpy(out_np)

        # return {
        #     "feature_maps": feature_maps
        # }

        flat_np = raw.reshape(self.output_shape)

        # 手工恢复成 FoundPose 后续需要的 NCHW
        feature_maps_np = flat_np.reshape(1, 1024, 30, 30)

        feature_maps = torch.from_numpy(feature_maps_np.astype(np.float32, copy=False))
        return {"feature_maps": feature_maps}

    def release(self):
        # 释放顺序尽量和申请顺序相反
        if self.input_buffer is not None:
            acl.destroy_data_buffer(self.input_buffer)
            self.input_buffer = None

        if self.output_buffer is not None:
            acl.destroy_data_buffer(self.output_buffer)
            self.output_buffer = None

        if self.input_dataset is not None:
            acl.mdl.destroy_dataset(self.input_dataset)
            self.input_dataset = None

        if self.output_dataset is not None:
            acl.mdl.destroy_dataset(self.output_dataset)
            self.output_dataset = None

        if self.input_dev is not None:
            acl.rt.free(self.input_dev)
            self.input_dev = None

        if self.output_dev is not None:
            acl.rt.free(self.output_dev)
            self.output_dev = None

        if self.model_desc is not None:
            acl.mdl.destroy_desc(self.model_desc)
            self.model_desc = None

        if self.model_id is not None:
            acl.mdl.unload(self.model_id)
            self.model_id = None

        if self.context is not None:
            acl.rt.destroy_context(self.context)
            self.context = None

        acl.rt.reset_device(self.device_id)
        acl.finalize()

    def __del__(self):
        try:
            self.release()
        except Exception:
            pass