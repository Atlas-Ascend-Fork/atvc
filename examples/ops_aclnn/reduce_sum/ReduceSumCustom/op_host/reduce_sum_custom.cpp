/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <vector>

#include "reduce/host/reduce_host.h"
#include "register/op_def_registry.h"

using ReduceOpTraitsFloat = ATVC::OpTraits<ATVC::OpInputs<float>, ATVC::OpOutputs<float>>;
using ReduceOpTraitsInt = ATVC::OpTraits<ATVC::OpInputs<int32_t>, ATVC::OpOutputs<int32_t>>;

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::StorageShape *inputShape = context->GetInputShape(0);
    const gert::CompileTimeTensorDesc *inputDesc = context->GetInputDesc(0);
    const gert::RuntimeAttrs *runtimeAttrs = context->GetAttrs();
    ATVC::ReduceParam *tiling = context->GetTilingData<ATVC::ReduceParam>();
    if (inputShape == nullptr || inputDesc == nullptr || runtimeAttrs == nullptr || tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }
    // 获取dim值
    const gert::TypedContinuousVector<int64_t> *attr0 = runtimeAttrs->GetListInt(0);
    if (attr0 == nullptr || (attr0->GetSize() > 0 && attr0->GetData() == nullptr)) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape &inputShape0 = inputShape->GetOriginShape();
    std::vector<int64_t> shapeIn;
    shapeIn.reserve(inputShape0.GetDimNum());
    for (size_t i = 0; i < inputShape0.GetDimNum(); i++) {
        shapeIn.push_back(inputShape0.GetDim(i));
    }
    std::vector<int64_t> dim;
    if (attr0->GetSize() > 0) {
        const int64_t *arr = attr0->GetData();
        dim.assign(arr, arr + attr0->GetSize());
    }
    ATVC::ReducePolicy policy = {0, 0, 0};
    // default value is missed, need to restore
    tiling->nBufferNum = 2; // 2 : default value
    bool tilingSuccess = false;
    if (inputDesc->GetDataType() == ge::DataType::DT_FLOAT) {
         // ReduceOpTraitsFloat为Reduce算子描述原型，根据算子输入shape和dim计算出Tiling数据后填入tiling中
        tilingSuccess = ATVC::Host::CalcReduceTiling<ReduceOpTraitsFloat>(shapeIn, dim, &policy, tiling);
    } else if (inputDesc->GetDataType() == ge::DataType::DT_INT32) {
        tilingSuccess = ATVC::Host::CalcReduceTiling<ReduceOpTraitsInt>(shapeIn, dim, &policy, tiling);
    } else {
        return ge::GRAPH_FAILED;
    }
    if (!tilingSuccess) {
        return ge::GRAPH_FAILED;
    }
    // 设置tiling的policyId为policy的id
    tiling->policyId = policy.getID();
    context->SetBlockDim(tiling->tilingData.coreNum);
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context)
{
    if (context == nullptr) {
        return GRAPH_FAILED;
    }
    const gert::Shape *x1_shape = context->GetInputShape(0);
    gert::Shape *y_shape = context->GetOutputShape(0);
    const gert::RuntimeAttrs *runtimeAttrs = context->GetAttrs();
    if (x1_shape == nullptr || y_shape == nullptr || runtimeAttrs == nullptr) {
        return GRAPH_FAILED;
    }
    const gert::TypedContinuousVector<int64_t> *attr0 = runtimeAttrs->GetListInt(0);
    if (attr0 == nullptr || (attr0->GetSize() > 0 && attr0->GetData() == nullptr)) {
        return GRAPH_FAILED;
    }
    const size_t dimNum = x1_shape->GetDimNum();
    std::vector<int64_t> dim;
    dim.reserve(attr0->GetSize());
    for (size_t i = 0; i < attr0->GetSize(); i++) {
        int64_t axis = attr0->GetData()[i];
        if (axis < 0) {
            axis += static_cast<int64_t>(dimNum);
        }
        if (axis < 0 || axis >= static_cast<int64_t>(dimNum) ||
            std::find(dim.begin(), dim.end(), axis) != dim.end()) {
            return GRAPH_FAILED;
        }
        dim.push_back(axis);
    }
    *y_shape = *x1_shape;
    for (int64_t axis : dim) {
        y_shape->SetDim(static_cast<size_t>(axis), 1);
    }
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    if (context == nullptr) {
        return GRAPH_FAILED;
    }
    const auto inputDataType = context->GetInputDataType(0);
    if (inputDataType != ge::DT_FLOAT && inputDataType != ge::DT_INT32) {
        return GRAPH_FAILED;
    }
    return context->SetOutputDataType(0, inputDataType);
}
}  // namespace ge

namespace ops {
class ReduceSumCustom : public OpDef {
public:
    explicit ReduceSumCustom(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Attr("dim").AttrType(REQUIRED).ListInt();

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc).AddConfig("ascend910b");
    }
};
OP_ADD(ReduceSumCustom);
}  // namespace ops
