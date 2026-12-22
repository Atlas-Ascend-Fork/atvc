/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
 * FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
 * for the full text of the License.
 */

#include "elewise/host/elewise_host.h"
#include "register/op_def_registry.h"
#include <limits>

using AddOpTraitsFloat =
    ATVC::OpTraits<ATVC::OpInputs<float, float>, ATVC::OpOutputs<float>>;
using AddOpTraitsInt =
    ATVC::OpTraits<ATVC::OpInputs<int32_t, int32_t>, ATVC::OpOutputs<int32_t>>;

namespace ge {
static bool AreSameShape(const gert::Shape &lhs, const gert::Shape &rhs);
}

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  ATVC::EleWiseParam *tiling = context->GetTilingData<ATVC::EleWiseParam>();
  const auto inputShape = context->GetInputShape(0);
  const auto otherShape = context->GetInputShape(1);
  const auto inputDesc = context->GetInputDesc(0);
  if (tiling == nullptr || inputShape == nullptr || otherShape == nullptr ||
      inputDesc == nullptr) {
    return ge::GRAPH_FAILED;
  }
  if (!ge::AreSameShape(inputShape->GetOriginShape(),
                        otherShape->GetOriginShape())) {
    return ge::GRAPH_FAILED;
  }
  const int64_t totalLength = inputShape->GetOriginShape().GetShapeSize();
  if (totalLength < 0 ||
      totalLength > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
    return ge::GRAPH_FAILED;
  }
  bool tilingSuccess = false;
  if (inputDesc->GetDataType() == ge::DataType::DT_FLOAT) {
    // AddOpTraitsFloat为ADD算子描述原型，根据算子输入输出个数和实际元素数量计算出Tiling数据后填入tiling中
    tilingSuccess = ATVC::Host::CalcEleWiseTiling<AddOpTraitsFloat>(
        static_cast<int32_t>(totalLength), *tiling);
  } else if (inputDesc->GetDataType() == ge::DataType::DT_INT32) {
    tilingSuccess = ATVC::Host::CalcEleWiseTiling<AddOpTraitsInt>(
        static_cast<int32_t>(totalLength), *tiling);
  } else {
    return ge::GRAPH_FAILED;
  }
  if (!tilingSuccess) {
    return ge::GRAPH_FAILED;
  }
  // 设置tilingkey
  context->SetTilingKey(0);
  // 设置blockDim的大小
  context->SetBlockDim(tiling->tilingData.blockNum);
  // 设置Workspace的大小
  size_t *currentWorkspace = context->GetWorkspaceSizes(1);
  if (currentWorkspace == nullptr) {
    return ge::GRAPH_FAILED;
  }
  currentWorkspace[0] = 0;
  return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static bool AreSameShape(const gert::Shape &lhs, const gert::Shape &rhs) {
  if (lhs.GetDimNum() != rhs.GetDimNum()) {
    return false;
  }
  for (size_t i = 0; i < lhs.GetDimNum(); ++i) {
    if (lhs.GetDim(i) != rhs.GetDim(i)) {
      return false;
    }
  }
  return true;
}

static graphStatus InferShape(gert::InferShapeContext *context) {
  if (context == nullptr) {
    return GRAPH_FAILED;
  }
  const gert::Shape *x1_shape = context->GetInputShape(0);
  const gert::Shape *x2_shape = context->GetInputShape(1);
  gert::Shape *y_shape = context->GetOutputShape(0);
  if (x1_shape == nullptr || x2_shape == nullptr || y_shape == nullptr) {
    return GRAPH_FAILED;
  }
  if (!AreSameShape(*x1_shape, *x2_shape)) {
    return GRAPH_FAILED;
  }
  *y_shape = *x1_shape;
  return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context) {
  if (context == nullptr) {
    return GRAPH_FAILED;
  }
  const auto inputDataType = context->GetInputDataType(0);
  if (inputDataType != ge::DT_FLOAT && inputDataType != ge::DT_INT32) {
    return GRAPH_FAILED;
  }
  return context->SetOutputDataType(0, inputDataType);
}
} // namespace ge

namespace ops {
class AddCustom : public OpDef {
public:
  explicit AddCustom(const char *name) : OpDef(name) {
    this->Input("x")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT, ge::DT_INT32})
        .Format({ge::FORMAT_ND, ge::FORMAT_ND});
    this->Input("y")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT, ge::DT_INT32})
        .Format({ge::FORMAT_ND, ge::FORMAT_ND});
    this->Output("z")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT, ge::DT_INT32})
        .Format({ge::FORMAT_ND, ge::FORMAT_ND});

    this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
    this->AICore().SetTiling(optiling::TilingFunc).AddConfig("ascend910b");
  }
};
OP_ADD(AddCustom);
} // namespace ops
