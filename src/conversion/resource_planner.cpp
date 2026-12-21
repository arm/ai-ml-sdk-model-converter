/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
 */

#include "conversion/resource_planner.hpp"

#include "mlir/Dialect/SPIRV/IR/SPIRVTypes.h"
#include "mlir/Dialect/Tosa/IR/TosaOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "utils.hpp"

#define VGFLIB_VK_HELPERS
#include "vgf/vulkan_helpers.generated.hpp"

#include <algorithm>
#include <cassert>
#include <functional>
#include <iostream>
#include <iterator>

namespace mlir::model_converter_passes::detail {
namespace {

// As defined in vulkan_core.h
constexpr DescriptorType DESCRIPTOR_TYPE_TENSOR_ARM = 1000460000;
constexpr StringRef UNSIGNED_INPUT_OUTPUT_ATTR = "mlsdk.unsigned_input_output";
constexpr StringRef MIN_FILTER_ATTR = "min_filter";
constexpr StringRef MAG_FILTER_ATTR = "mag_filter";
constexpr StringRef ADDRESS_MODE_U_ATTR = "address_mode_u";
constexpr StringRef ADDRESS_MODE_V_ATTR = "address_mode_v";
constexpr StringRef BORDER_COLOR_ATTR = "border_color";

template <typename ParseFn> uint32_t parseSamplerEnumValue(const StringRef name, ParseFn &&parseFn) {
    if (name.empty()) {
        return UNSET_SAMPLER_VALUE;
    }
    const auto value = std::forward<ParseFn>(parseFn)(name.str());
    return value < 0 ? UNSET_SAMPLER_VALUE : static_cast<uint32_t>(value);
}

uint32_t parseSamplerFilter(const StringRef name) { return parseSamplerEnumValue(name, NameToFilterType); }

uint32_t parseSamplerAddressMode(const StringRef name) {
    return parseSamplerEnumValue(name, NameToSamplerAddressModeType);
}

uint32_t parseSamplerBorderColor(const StringRef name) { return parseSamplerEnumValue(name, NameToBorderColorType); }

DictionaryAttr getSamplerConfig(ArrayAttr samplerConfigsAttr, size_t index) {
    if (!samplerConfigsAttr || index >= samplerConfigsAttr.size()) {
        return nullptr;
    }
    return llvm::dyn_cast<DictionaryAttr>(samplerConfigsAttr[static_cast<unsigned>(index)]);
}

uint32_t getSamplerValue(DictionaryAttr samplerConfigAttr, StringRef key,
                         const std::function<uint32_t(StringRef)> &parseFn) {
    if (!samplerConfigAttr) {
        return UNSET_SAMPLER_VALUE;
    }
    auto valueAttr = samplerConfigAttr.getAs<StringAttr>(key);
    if (!valueAttr) {
        return UNSET_SAMPLER_VALUE;
    }
    return parseFn(valueAttr.getValue());
}

std::optional<SamplerConfigValues> getOptionalSamplerConfigValues(ArrayAttr samplerConfigsAttr, size_t index) {
    const auto samplerConfigAttr = getSamplerConfig(samplerConfigsAttr, index);
    if (!samplerConfigAttr || samplerConfigAttr.empty()) {
        return std::nullopt;
    }

    SamplerConfigValues samplerConfig;
    samplerConfig.minFilter = getSamplerValue(samplerConfigAttr, MIN_FILTER_ATTR, parseSamplerFilter);
    samplerConfig.magFilter = getSamplerValue(samplerConfigAttr, MAG_FILTER_ATTR, parseSamplerFilter);
    samplerConfig.addressModeU = getSamplerValue(samplerConfigAttr, ADDRESS_MODE_U_ATTR, parseSamplerAddressMode);
    samplerConfig.addressModeV = getSamplerValue(samplerConfigAttr, ADDRESS_MODE_V_ATTR, parseSamplerAddressMode);
    samplerConfig.borderColor = getSamplerValue(samplerConfigAttr, BORDER_COLOR_ATTR, parseSamplerBorderColor);
    return samplerConfig;
}

const std::vector<BindingSlotRef> &
getSegmentBindings(const std::map<SegmentId, std::vector<BindingSlotRef>> &bindingsBySegment, SegmentId segmentId) {
    static const std::vector<BindingSlotRef> emptyBindings;
    auto bindingsIt = bindingsBySegment.find(segmentId);
    if (bindingsIt == bindingsBySegment.end()) {
        return emptyBindings;
    }
    return bindingsIt->second;
}

} // namespace

namespace {
struct ScaledTensorTypeInfo {
    Type valueType;
    ScaledTensorConfigValues config;
};

FailureOr<ScaledTensorTypeInfo> decodeScaledTensorType(Type type, vgf::SequenceOp sequenceOp, StringRef role,
                                                       StringRef segmentName) {
    ScaledTensorTypeInfo info;
    Type scaleType;
    if (auto tosaType = llvm::dyn_cast<tosa::BlockScaledType>(type)) {
        info.valueType = tosaType.getValueType();
        info.config.blockShape = {tosa::BlockShapeAttr::getBlockShapeValue(tosaType.getBlockShape())};
        scaleType = tosaType.getScaleType();
    }
    if (auto spirvType = llvm::dyn_cast<spirv::TensorScaledBlockArmType>(type)) {
        info.valueType = spirvType.getValueType();
        scaleType = spirvType.getScaleType();
        for (const uint64_t dim : spirvType.getBlockShape()) {
            if (dim > std::numeric_limits<uint32_t>::max()) {
                sequenceOp.emitError("scaled tensor block dimension exceeds VGF uint32 range for ")
                    << role << " in segment " << segmentName;
                return failure();
            }
            info.config.blockShape.push_back(static_cast<uint32_t>(dim));
        }
    }
    if (!scaleType || !llvm::isa<Float8E8M0FNUType>(scaleType)) {
        sequenceOp.emitError("unsupported scale type for ") << role << " in segment " << segmentName;
        return failure();
    }
    if (!llvm::isa<Float8E4M3FNType, Float8E5M2Type>(info.valueType) && !requiresBlockScaling(info.valueType)) {
        sequenceOp.emitError("unsupported type for ") << role << " in segment " << segmentName;
        return failure();
    }
    return info;
}

} // namespace

LogicalResult ResourcePlanner::addScaledTensorConfigToComputeView(Value value, StringRef role, StringRef segmentName,
                                                                  ResourceViewKey &view) const {
    const auto type = llvm::dyn_cast<ShapedType>(value.getType());
    if (!type) {
        return success();
    }
    const auto elementType = type.getElementType();
    if (!llvm::isa<tosa::BlockScaledType, spirv::TensorScaledBlockArmType>(elementType)) {
        return success();
    }
    if (view.descriptorType != DESCRIPTOR_TYPE_TENSOR_ARM) {
        return _sequenceOp.emitError("block-scaled tensor compute resources require a tensor descriptor for ")
               << role << " in segment " << segmentName;
    }

    auto info = decodeScaledTensorType(elementType, _sequenceOp, role, segmentName);
    if (failed(info)) {
        return failure();
    }

    VGFBuilder::VkFormat expectedFormat;
    if (VGFBuilder::mlirTypeToVkFormat(info->valueType, expectedFormat, isUnsignedValue(value)).failed()) {
        return _sequenceOp.emitError("unsupported type for ") << role << " in segment " << segmentName;
    }
    if (view.vkFormat != static_cast<FormatType>(expectedFormat)) {
        return _sequenceOp.emitError(
                   "block-scaled tensor compute resource value format does not match its tensor value type for ")
               << role << " in segment " << segmentName;
    }
    view.scaledTensorConfig = info->config;
    return success();
}

ResourcePlanner::ResourcePlanner(vgf::SequenceOp &sequenceOp)
    : _sequenceOp(sequenceOp), _sequenceOutputOp(sequenceOp.front().getTerminator()),
      _bindingId(sequenceOp.getNumArguments()) {
    _resourcePlan.sequenceInputValues.assign(sequenceOp.getArguments().begin(), sequenceOp.getArguments().end());
    _resourcePlan.sequenceOutputValues.assign(_sequenceOutputOp->getOperands().begin(),
                                              _sequenceOutputOp->getOperands().end());
    for (const auto &[outputIndex, outputValue] : llvm::enumerate(_sequenceOutputOp->getOperands())) {
        _sequenceOutputIndices[outputValue] = static_cast<uint32_t>(outputIndex);
    }
}

LogicalResult ResourcePlanner::buildPlan() {
    if (collectSequenceInputs().failed() || collectIntermediates().failed() || collectSequenceOutputs().failed()) {
        return failure();
    }

    return finalizePlannedValues();
}

const ResourcePlan &ResourcePlanner::getPlan() const { return _resourcePlan; }

bool ResourcePlanner::isSequenceInputOperand(Value operand) const {
    return std::any_of(_sequenceOp.getArguments().begin(), _sequenceOp.getArguments().end(),
                       [&](const Value sequenceOpArgument) { return sequenceOpArgument == operand; });
}

bool ResourcePlanner::isSequenceOutputOperand(Value operand) const { return _sequenceOutputIndices.contains(operand); }

bool ResourcePlanner::getSequenceInputUnsigned(uint32_t inputIndex) const {
    if (auto unsignedAttr = _sequenceOp.getArgAttrOfType<BoolAttr>(inputIndex, UNSIGNED_INPUT_OUTPUT_ATTR)) {
        return unsignedAttr.getValue();
    }
    return false;
}

bool ResourcePlanner::getSequenceOutputUnsigned(uint32_t outputIndex) const {
    if (auto unsignedAttr = _sequenceOp.getResultAttrOfType<BoolAttr>(outputIndex, UNSIGNED_INPUT_OUTPUT_ATTR)) {
        return unsignedAttr.getValue();
    }
    return false;
}

bool ResourcePlanner::isUnsignedValue(Value value) const {
    if (isSequenceInputOperand(value)) {
        return getSequenceInputUnsigned(llvm::cast<BlockArgument>(value).getArgNumber());
    }
    auto outputIndexIt = _sequenceOutputIndices.find(value);
    return outputIndexIt != _sequenceOutputIndices.end() && getSequenceOutputUnsigned(outputIndexIt->second);
}

FailureOr<std::vector<int64_t>> ResourcePlanner::getValueShape(Value value) const {
    const ShapedType type = (isSequenceInputOperand(value) || isSequenceOutputOperand(value))
                                ? llvm::dyn_cast<ShapedType>(value.getType())
                                : convertShapedType(value.getType());
    if (!type) {
        return _sequenceOp.emitError("expected shaped value when serializing VGF resources");
    }
    return flagAnyDynamicDims(type.getShape());
}

FailureOr<ResourceViewKey> ResourcePlanner::getResourceViewFromType(Value value, StringRef role,
                                                                    StringRef segmentName) const {
    VGFBuilder::VkFormat vkFormat;
    const ShapedType shapedType = (isSequenceInputOperand(value) || isSequenceOutputOperand(value))
                                      ? llvm::dyn_cast<ShapedType>(value.getType())
                                      : convertShapedType(value.getType());
    if (!shapedType) {
        return _sequenceOp.emitError("expected shaped value for ") << role << " in segment " << segmentName;
    }

    Type type = shapedType.getElementType();
    if (requiresBlockScaling(type)) {
        return _sequenceOp.emitError("unsupported type for ") << role << " in segment " << segmentName;
    }
    std::optional<ScaledTensorConfigValues> scaledTensorConfig;
    if (llvm::isa<tosa::BlockScaledType, spirv::TensorScaledBlockArmType>(type)) {
        auto info = decodeScaledTensorType(type, _sequenceOp, role, segmentName);
        if (failed(info)) {
            return failure();
        }
        type = info->valueType;
        scaledTensorConfig = info->config;
    }

    if (VGFBuilder::mlirTypeToVkFormat(type, vkFormat, isUnsignedValue(value)).failed()) {
        return _sequenceOp.emitError("unsupported type for ") << role << " in segment " << segmentName;
    }

    return ResourceViewKey{DESCRIPTOR_TYPE_TENSOR_ARM, static_cast<FormatType>(vkFormat), scaledTensorConfig};
}

FailureOr<ResourceViewKey> ResourcePlanner::getResourceViewFromShaderPlaceholder(Value value, StringRef role,
                                                                                 StringRef segmentName,
                                                                                 Attribute descriptorType,
                                                                                 Attribute format) const {
    if (auto type = llvm::dyn_cast<ShapedType>(value.getType()); type && requiresBlockScaling(type.getElementType())) {
        return _sequenceOp.emitError("value type requires a block-scaled tensor for ")
               << role << " in segment " << segmentName;
    }
    ResourceViewKey view{NameToDescriptorType(llvm::cast<StringAttr>(descriptorType).getValue().str()),
                         NameToFormatType(llvm::cast<StringAttr>(format).getValue().str())};
    if (view.vkFormat < 0) {
        return _sequenceOp.emitError("unknown Vulkan value format ")
               << llvm::cast<StringAttr>(format).getValue() << " for " << role << " in segment " << segmentName;
    }
    if (failed(addScaledTensorConfigToComputeView(value, role, segmentName, view))) {
        return failure();
    }
    switch (view.vkFormat) {
    case VGFBuilder::VK_FORMAT_OCPMXFP_32_SFLOAT_BLOCK_FPENCODING_FLOAT6E2M3_ARM:
    case VGFBuilder::VK_FORMAT_OCPMXFP_32_SFLOAT_BLOCK_FPENCODING_FLOAT6E3M2_ARM:
    case VGFBuilder::VK_FORMAT_OCPMXFP_32_SFLOAT_BLOCK_FPENCODING_FLOAT4E2M1_ARM:
    case VGFBuilder::VK_FORMAT_R8_SFLOAT_FPENCODING_MXINT8_ARM:
        if (!view.scaledTensorConfig) {
            return _sequenceOp.emitError("block-scaled Vulkan value format requires a block-scaled tensor type for ")
                   << role << " in segment " << segmentName;
        }
        break;
    default:
        break;
    }
    return view;
}

ResourceKey ResourcePlanner::makeResourceKey(ResourceCategory category, const ResourceViewKey &view,
                                             std::optional<SamplerConfigValues> samplerConfig) {
    return ResourceKey{category, view, samplerConfig};
}

FailureOr<PlannedValue *> ResourcePlanner::ensurePlannedValue(Value value, std::optional<uint32_t> bindingIndex) {
    auto [it, inserted] = _resourcePlan.plannedValues.try_emplace(value);
    auto &plan = it->second;
    if (inserted) {
        auto shape = getValueShape(value);
        if (failed(shape)) {
            _resourcePlan.plannedValues.erase(it);
            return failure();
        }
        plan.shape = std::move(*shape);
    }

    if (bindingIndex.has_value()) {
        if (!plan.bindingAssigned) {
            plan.bindingIndex = *bindingIndex;
            plan.bindingAssigned = true;
        } else if (plan.bindingIndex != *bindingIndex) {
            return _sequenceOp.emitError("logical value changed VGF binding index");
        }
    }

    return &plan;
}

void ResourcePlanner::appendResourceRequirement(PlannedValue &plan, const ResourceKey &resourceKey, bool isProducer) {
    if (std::find(plan.resourceOrder.begin(), plan.resourceOrder.end(), resourceKey) == plan.resourceOrder.end()) {
        plan.resourceOrder.push_back(resourceKey);
    }
    if (isProducer) {
        plan.producerResource = resourceKey;
    }
}

LogicalResult ResourcePlanner::appendAttachment(std::vector<SegmentAttachment> &attachments, vgf::SegmentOp segmentOp,
                                                Value value, bool isOutput, const ResourceKey &resourceKey,
                                                std::optional<int64_t> descriptorSet,
                                                std::optional<uint32_t> descriptorBinding, bool isProducer) {
    auto planIt = _resourcePlan.plannedValues.find(value);
    assert(planIt != _resourcePlan.plannedValues.end());
    if (resourceKey.view.scaledTensorConfig) {
        const auto [it, inserted] = _scaledSegmentTypes.try_emplace(value, segmentOp.getSegmentType());
        if (!inserted && it->second != segmentOp.getSegmentType()) {
            return segmentOp.emitError(
                "block-scaled tensor resources shared between graph and compute segments are not supported");
        }
    }
    appendResourceRequirement(planIt->second, resourceKey, isProducer);
    const auto segmentId = segmentOp->getAttrOfType<IntegerAttr>("segment_id").getUInt();
    attachments.push_back({segmentId, value, isOutput, resourceKey, descriptorSet, descriptorBinding});
    return success();
}

LogicalResult ResourcePlanner::collectSequenceInputs() {
    for (auto operand : _sequenceOp.getArguments()) {
        auto plan = ensurePlannedValue(operand, llvm::cast<BlockArgument>(operand).getArgNumber());
        if (failed(plan)) {
            return failure();
        }

        const WalkResult inputWalkResult = _sequenceOp.walk([&](vgf::SegmentOp segmentOp) {
            const auto segmentType = segmentOp.getSegmentType();
            const auto segmentName = segmentOp.getSymName().str();
            auto *runSegmentOp = segmentOp->getNextNode();

            WalkResult segmentWalkResult;
            if (segmentType == vgf::SegmentTypeEnum::COMPUTE) {
                segmentWalkResult = segmentOp.walk([&](vgf::ShaderPlaceholderOp shaderPlaceholderOp) {
                    size_t ioIndex = 0;
                    for (const auto &[inputBinding, inputDescriptorType, inputVkFormat, inputDescriptorSet, input] :
                         llvm::zip(shaderPlaceholderOp.getInputBindings(),
                                   shaderPlaceholderOp.getInputVkDescriptorTypes(),
                                   shaderPlaceholderOp.getInputVkFormats(),
                                   shaderPlaceholderOp.getInputDescriptorSets(), runSegmentOp->getOperands())) {
                        if (input == operand) {
                            auto view = getResourceViewFromShaderPlaceholder(input, "input", segmentName,
                                                                             inputDescriptorType, inputVkFormat);
                            if (failed(view)) {
                                return WalkResult::interrupt();
                            }
                            if (appendAttachment(
                                    _resourcePlan.sequenceInputAttachments, segmentOp, input, false,
                                    makeResourceKey(ResourceCategory::INPUT, *view,
                                                    getOptionalSamplerConfigValues(
                                                        shaderPlaceholderOp.getInputSamplerConfigsAttr(), ioIndex)),
                                    inputDescriptorSet, static_cast<uint32_t>(inputBinding))
                                    .failed()) {
                                return WalkResult::interrupt();
                            }
                        }
                        ++ioIndex;
                    }

                    return WalkResult::advance();
                });
            } else if (segmentType == vgf::SegmentTypeEnum::GRAPH) {
                segmentWalkResult = segmentOp.walk([&](spirv::ModuleOp spirvModuleOp) {
                    WalkResult spirvModuleWalkResult = spirvModuleOp.walk([&](spirv::GraphARMOp) {
                        for (const auto &input : runSegmentOp->getOperands()) {
                            if (input == operand) {
                                auto view = getResourceViewFromType(input, "input", segmentName);
                                if (failed(view)) {
                                    return WalkResult::interrupt();
                                }
                                if (appendAttachment(_resourcePlan.sequenceInputAttachments, segmentOp, input, false,
                                                     makeResourceKey(ResourceCategory::INPUT, *view))
                                        .failed()) {
                                    return WalkResult::interrupt();
                                }
                            }
                        }

                        return WalkResult::advance();
                    });
                    return spirvModuleWalkResult;
                });
            } else {
                llvm::errs() << "Invalid segment type in sequence module\n";
                return WalkResult::interrupt();
            }
            return segmentWalkResult;
        });

        if (inputWalkResult.wasInterrupted()) {
            return failure();
        }

        auto &plannedValue = **plan;
        if (!hasResourceCategory(plannedValue, ResourceCategory::INPUT)) {
            auto view = getResourceViewFromType(operand, "input", "sequence_input");
            if (failed(view)) {
                return failure();
            }
            appendResourceRequirement(plannedValue, makeResourceKey(ResourceCategory::INPUT, *view), false);
        }
    }

    return success();
}

LogicalResult ResourcePlanner::collectIntermediates() {
    const WalkResult intermediateWalkResult = _sequenceOp.walk([&](vgf::SegmentOp segmentOp) {
        const auto segmentType = segmentOp.getSegmentType();
        const auto segmentName = segmentOp.getSymName().str();
        auto *runSegmentOp = segmentOp->getNextNode();

        WalkResult segmentWalkResult;
        if (segmentType == vgf::SegmentTypeEnum::COMPUTE) {
            segmentWalkResult = segmentOp.walk([&](vgf::ShaderPlaceholderOp shaderPlaceholderOp) {
                size_t ioIndex = 0;
                for (const auto &[inputBinding, inputDescriptorType, inputVkFormat, inputDescriptorSet, input] :
                     llvm::zip(shaderPlaceholderOp.getInputBindings(), shaderPlaceholderOp.getInputVkDescriptorTypes(),
                               shaderPlaceholderOp.getInputVkFormats(), shaderPlaceholderOp.getInputDescriptorSets(),
                               runSegmentOp->getOperands())) {
                    if (!isSequenceInputOperand(input)) {
                        auto plan = ensurePlannedValue(input);
                        if (failed(plan)) {
                            return WalkResult::interrupt();
                        }
                        auto &plannedValue = **plan;
                        if (!plannedValue.bindingAssigned) {
                            plannedValue.bindingIndex = _bindingId++;
                            plannedValue.bindingAssigned = true;
                            _resourcePlan.intermediateValues.push_back(input);
                        }

                        auto view = getResourceViewFromShaderPlaceholder(input, "input", segmentName,
                                                                         inputDescriptorType, inputVkFormat);
                        if (failed(view)) {
                            return WalkResult::interrupt();
                        }
                        if (appendAttachment(
                                _resourcePlan.intermediateAttachments, segmentOp, input, false,
                                makeResourceKey(ResourceCategory::INTERMEDIATE, *view,
                                                getOptionalSamplerConfigValues(
                                                    shaderPlaceholderOp.getInputSamplerConfigsAttr(), ioIndex)),
                                inputDescriptorSet, static_cast<uint32_t>(inputBinding))
                                .failed()) {
                            return WalkResult::interrupt();
                        }
                    }
                    ++ioIndex;
                }

                ioIndex = 0;
                for (const auto &[outputBinding, outputDescriptorType, outputVkFormat, outputDescriptorSet, result] :
                     llvm::zip(shaderPlaceholderOp.getOutputBindings(),
                               shaderPlaceholderOp.getOutputVkDescriptorTypes(),
                               shaderPlaceholderOp.getOutputVkFormats(), shaderPlaceholderOp.getOutputDescriptorSets(),
                               runSegmentOp->getResults())) {
                    if (!isSequenceOutputOperand(result)) {
                        auto plan = ensurePlannedValue(result);
                        if (failed(plan)) {
                            return WalkResult::interrupt();
                        }
                        auto &plannedValue = **plan;
                        if (!plannedValue.bindingAssigned) {
                            plannedValue.bindingIndex = _bindingId++;
                            plannedValue.bindingAssigned = true;
                            _resourcePlan.intermediateValues.push_back(result);
                        }

                        auto view = getResourceViewFromShaderPlaceholder(result, "result", segmentName,
                                                                         outputDescriptorType, outputVkFormat);
                        if (failed(view)) {
                            return WalkResult::interrupt();
                        }
                        if (appendAttachment(
                                _resourcePlan.intermediateAttachments, segmentOp, result, true,
                                makeResourceKey(ResourceCategory::INTERMEDIATE, *view,
                                                getOptionalSamplerConfigValues(
                                                    shaderPlaceholderOp.getOutputSamplerConfigsAttr(), ioIndex)),
                                outputDescriptorSet, static_cast<uint32_t>(outputBinding), true)
                                .failed()) {
                            return WalkResult::interrupt();
                        }
                    }
                    ++ioIndex;
                }
                return WalkResult::advance();
            });
        } else if (segmentType == vgf::SegmentTypeEnum::GRAPH) {
            segmentWalkResult = segmentOp.walk([&](spirv::ModuleOp spirvModuleOp) {
                WalkResult spirvModuleWalkResult = spirvModuleOp.walk([&](spirv::GraphARMOp) {
                    for (const auto &input : runSegmentOp->getOperands()) {
                        if (!isSequenceInputOperand(input)) {
                            auto view = getResourceViewFromType(input, "input", segmentName);
                            if (failed(view)) {
                                return WalkResult::interrupt();
                            }

                            auto plan = ensurePlannedValue(input);
                            if (failed(plan)) {
                                return WalkResult::interrupt();
                            }
                            auto &plannedValue = **plan;
                            if (!plannedValue.bindingAssigned) {
                                plannedValue.bindingIndex = _bindingId++;
                                plannedValue.bindingAssigned = true;
                                _resourcePlan.intermediateValues.push_back(input);
                            }

                            if (appendAttachment(_resourcePlan.intermediateAttachments, segmentOp, input, false,
                                                 makeResourceKey(ResourceCategory::INTERMEDIATE, *view))
                                    .failed()) {
                                return WalkResult::interrupt();
                            }
                        }
                    }

                    for (const auto &result : runSegmentOp->getResults()) {
                        if (!isSequenceOutputOperand(result)) {
                            auto view = getResourceViewFromType(result, "result", segmentName);
                            if (failed(view)) {
                                return WalkResult::interrupt();
                            }

                            auto plan = ensurePlannedValue(result);
                            if (failed(plan)) {
                                return WalkResult::interrupt();
                            }
                            auto &plannedValue = **plan;
                            if (!plannedValue.bindingAssigned) {
                                plannedValue.bindingIndex = _bindingId++;
                                plannedValue.bindingAssigned = true;
                                _resourcePlan.intermediateValues.push_back(result);
                            }

                            if (appendAttachment(_resourcePlan.intermediateAttachments, segmentOp, result, true,
                                                 makeResourceKey(ResourceCategory::INTERMEDIATE, *view), std::nullopt,
                                                 std::nullopt, true)
                                    .failed()) {
                                return WalkResult::interrupt();
                            }
                        }
                    }
                    return WalkResult::advance();
                });
                return spirvModuleWalkResult;
            });
        } else {
            return WalkResult::interrupt();
        }
        return segmentWalkResult;
    });

    return success(!intermediateWalkResult.wasInterrupted());
}

bool ResourcePlanner::hasResourceCategory(const PlannedValue &plan, ResourceCategory category) const {
    return std::any_of(plan.resourceOrder.begin(), plan.resourceOrder.end(),
                       [&](const ResourceKey &key) { return key.category == category; });
}

std::optional<ResourceKey> ResourcePlanner::getCanonicalResource(const PlannedValue &plan,
                                                                 ResourceCategory category) const {
    if (plan.producerResource.has_value() && plan.producerResource->category == category) {
        return plan.producerResource;
    }
    auto resourceIt = std::find_if(plan.resourceOrder.begin(), plan.resourceOrder.end(),
                                   [&](const ResourceKey &key) { return key.category == category; });
    if (resourceIt == plan.resourceOrder.end()) {
        return std::nullopt;
    }
    return *resourceIt;
}

LogicalResult ResourcePlanner::collectSequenceOutputs() {
    for (auto operand : _sequenceOutputOp->getOperands()) {
        auto plan = ensurePlannedValue(operand);
        if (failed(plan)) {
            return failure();
        }
        auto &plannedValue = **plan;
        if (!plannedValue.bindingAssigned) {
            plannedValue.bindingIndex = _bindingId++;
            plannedValue.bindingAssigned = true;
        }

        const WalkResult outputWalkResult = _sequenceOp.walk([&](vgf::SegmentOp segmentOp) {
            const auto segmentType = segmentOp.getSegmentType();
            const auto segmentName = segmentOp.getSymName().str();
            auto *runSegmentOp = segmentOp->getNextNode();

            WalkResult segmentWalkResult;
            if (segmentType == vgf::SegmentTypeEnum::COMPUTE) {
                segmentWalkResult = segmentOp.walk([&](vgf::ShaderPlaceholderOp shaderPlaceholderOp) {
                    size_t ioIndex = 0;
                    for (const auto &[outputBinding, outputDescriptorType, outputVkFormat, outputDescriptorSet,
                                      result] :
                         llvm::zip(shaderPlaceholderOp.getOutputBindings(),
                                   shaderPlaceholderOp.getOutputVkDescriptorTypes(),
                                   shaderPlaceholderOp.getOutputVkFormats(),
                                   shaderPlaceholderOp.getOutputDescriptorSets(), runSegmentOp->getResults())) {
                        if (result == operand) {
                            auto view = getResourceViewFromShaderPlaceholder(result, "result", segmentName,
                                                                             outputDescriptorType, outputVkFormat);
                            if (failed(view)) {
                                return WalkResult::interrupt();
                            }
                            if (appendAttachment(
                                    _resourcePlan.sequenceOutputAttachments, segmentOp, result, true,
                                    makeResourceKey(ResourceCategory::OUTPUT, *view,
                                                    getOptionalSamplerConfigValues(
                                                        shaderPlaceholderOp.getOutputSamplerConfigsAttr(), ioIndex)),
                                    outputDescriptorSet, static_cast<uint32_t>(outputBinding), true)
                                    .failed()) {
                                return WalkResult::interrupt();
                            }
                        }
                        ++ioIndex;
                    }

                    return WalkResult::advance();
                });
            } else if (segmentType == vgf::SegmentTypeEnum::GRAPH) {
                segmentWalkResult = segmentOp.walk([&](spirv::ModuleOp spirvModuleOp) {
                    WalkResult spirvModuleWalkResult = spirvModuleOp.walk([&](spirv::GraphARMOp) {
                        for (const auto &result : runSegmentOp->getResults()) {
                            if (result == operand) {
                                auto view = getResourceViewFromType(result, "result", segmentName);
                                if (failed(view)) {
                                    return WalkResult::interrupt();
                                }
                                if (appendAttachment(_resourcePlan.sequenceOutputAttachments, segmentOp, result, true,
                                                     makeResourceKey(ResourceCategory::OUTPUT, *view), std::nullopt,
                                                     std::nullopt, true)
                                        .failed()) {
                                    return WalkResult::interrupt();
                                }
                            }
                        }

                        return WalkResult::advance();
                    });
                    return spirvModuleWalkResult;
                });
            } else {
                return WalkResult::interrupt();
            }
            return segmentWalkResult;
        });

        if (outputWalkResult.wasInterrupted()) {
            return failure();
        }

        if (!hasResourceCategory(plannedValue, ResourceCategory::OUTPUT)) {
            auto view = getResourceViewFromType(operand, "result", "sequence_output");
            if (failed(view)) {
                return failure();
            }
            appendResourceRequirement(plannedValue, makeResourceKey(ResourceCategory::OUTPUT, *view), true);
        }
    }

    return success();
}

LogicalResult ResourcePlanner::finalizePlannedValues() {
    for (auto operand : _sequenceOp.getArguments()) {
        if (isSequenceOutputOperand(operand)) {
            _resourcePlan.plannedValues[operand].passthroughOutputBinding = _bindingId++;
        }
        if (finalizePlannedValue(operand).failed()) {
            return failure();
        }
    }
    for (auto value : _resourcePlan.intermediateValues) {
        if (finalizePlannedValue(value).failed()) {
            return failure();
        }
    }
    for (auto operand : _sequenceOutputOp->getOperands()) {
        if (finalizePlannedValue(operand).failed()) {
            return failure();
        }
    }
    return success();
}

LogicalResult ResourcePlanner::finalizePlannedValue(Value value) {
    auto planIt = _resourcePlan.plannedValues.find(value);
    if (planIt == _resourcePlan.plannedValues.end()) {
        return success();
    }

    auto &plan = planIt->second;
    if (plan.resourceOrder.empty()) {
        return success();
    }

    const auto scaledResource =
        std::find_if(plan.resourceOrder.begin(), plan.resourceOrder.end(),
                     [](const ResourceKey &key) { return key.view.scaledTensorConfig.has_value(); });
    if (plan.resourceOrder.size() > 1 && scaledResource != plan.resourceOrder.end()) {
        const auto scaledFormat = scaledResource->view.vkFormat;
        const auto &scaledConfig = scaledResource->view.scaledTensorConfig;
        for (const auto &resource : plan.resourceOrder) {
            if (resource.category == ResourceCategory::CONSTANT) {
                return _sequenceOp.emitError("block-scaled tensor alias groups cannot contain constant resources");
            }
            if (resource.view.descriptorType != DESCRIPTOR_TYPE_TENSOR_ARM) {
                return _sequenceOp.emitError("block-scaled tensor alias groups must contain only tensor resources");
            }
            if (resource.view.vkFormat != scaledFormat) {
                return _sequenceOp.emitError("block-scaled tensor alias group members must use matching value formats");
            }
            if (!(resource.view.scaledTensorConfig == scaledConfig)) {
                return _sequenceOp.emitError(
                    "block-scaled tensor alias group members must use matching scale formats and block shapes");
            }
        }
    }
    if (plan.resourceOrder.size() > 1 && !plan.aliasGroupId.has_value()) {
        assert(_nextAliasGroupId != INVALID_ALIAS_GROUP_ID && "exhausted alias group ids");
        plan.aliasGroupId = _nextAliasGroupId++;
    }
    return success();
}

ResourcePlanEncoder::ResourcePlanEncoder(const ResourcePlan &resourcePlan, VGFBuilder &vgfBuilder)
    : _resourcePlan(resourcePlan), _vgfBuilder(vgfBuilder) {}

const std::vector<BindingSlotRef> &EncodedResourcePlan::getSegmentInputBindings(SegmentId segmentId) const {
    return getSegmentBindings(segmentInputBindings, segmentId);
}

const std::vector<BindingSlotRef> &EncodedResourcePlan::getSegmentOutputBindings(SegmentId segmentId) const {
    return getSegmentBindings(segmentOutputBindings, segmentId);
}

const EncodedResourcePlan &ResourcePlanEncoder::encode() {
    materializeBindings();
    return _encodedPlan;
}

std::optional<ResourceKey> ResourcePlanEncoder::getCanonicalResource(const PlannedValue &plan,
                                                                     ResourceCategory category) {
    if (plan.producerResource.has_value() && plan.producerResource->category == category) {
        return plan.producerResource;
    }
    auto resourceIt = std::find_if(plan.resourceOrder.begin(), plan.resourceOrder.end(),
                                   [&](const ResourceKey &key) { return key.category == category; });
    if (resourceIt == plan.resourceOrder.end()) {
        return std::nullopt;
    }
    return *resourceIt;
}

void ResourcePlanEncoder::addBindingToDescriptorSet(SegmentId segmentId, int64_t descriptorSet,
                                                    BindingSlotRef bindingSlotRef) {
    const auto descriptorSetIndex = static_cast<uint32_t>(descriptorSet);
    auto &bindingRefs = _segmentDescriptorSetBindingRefs[segmentId][descriptorSetIndex];
    if (bindingRefs.insert(bindingSlotRef.reference).second) {
        _encodedPlan.segmentDescriptorSetBindings[segmentId][descriptorSetIndex].push_back(bindingSlotRef);
    }
}

ResourceRef ResourcePlanEncoder::createResource(const PlannedValue &plan, const ResourceKey &resourceKey) {
    switch (resourceKey.category) {
    case ResourceCategory::INPUT:
        return _vgfBuilder.getEncoder().AddInputResource(resourceKey.view.descriptorType, resourceKey.view.vkFormat,
                                                         plan.shape, {}, plan.aliasGroupId);
    case ResourceCategory::OUTPUT:
        return _vgfBuilder.getEncoder().AddOutputResource(resourceKey.view.descriptorType, resourceKey.view.vkFormat,
                                                          plan.shape, {}, plan.aliasGroupId);
    case ResourceCategory::INTERMEDIATE:
        return _vgfBuilder.getEncoder().AddIntermediateResource(
            resourceKey.view.descriptorType, resourceKey.view.vkFormat, plan.shape, {}, plan.aliasGroupId);
    case ResourceCategory::CONSTANT:
        assert(false && "planned VGF resources must not be constants");
        return ResourceRef{0};
    }
    assert(false && "invalid planned VGF resource category");
    return ResourceRef{0};
}

void ResourcePlanEncoder::addSamplerConfig(ResourceRef resourceRef, const ResourceKey &resourceKey) {
    if (!resourceKey.samplerConfig.has_value()) {
        return;
    }

    const auto &samplerConfig = *resourceKey.samplerConfig;
    _vgfBuilder.getEncoder().AddSamplerConfig(resourceRef, samplerConfig.minFilter, samplerConfig.magFilter,
                                              samplerConfig.addressModeU, samplerConfig.addressModeV,
                                              samplerConfig.borderColor);
}

void ResourcePlanEncoder::addScaledTensorConfig(ResourceRef resourceRef, const ResourceKey &resourceKey) {
    if (!resourceKey.view.scaledTensorConfig.has_value()) {
        return;
    }

    const auto &scaledTensorConfig = *resourceKey.view.scaledTensorConfig;
    _vgfBuilder.getEncoder().AddScaledTensorConfig(resourceRef, scaledTensorConfig.blockShape,
                                                   scaledTensorConfig.scaleFormat);
}

ResourceRef ResourcePlanEncoder::getOrCreateResource(Value value, const ResourceKey &resourceKey) {
    auto planIt = _resourcePlan.plannedValues.find(value);
    assert(planIt != _resourcePlan.plannedValues.end());
    const auto &plan = planIt->second;
    auto &encodedValue = _encodedValues[value];

    auto resourceIt = encodedValue.resources.find(resourceKey);
    if (resourceIt == encodedValue.resources.end()) {
        const ResourceRef resourceRef = createResource(plan, resourceKey);
        addSamplerConfig(resourceRef, resourceKey);
        addScaledTensorConfig(resourceRef, resourceKey);
        resourceIt = encodedValue.resources.emplace(resourceKey, resourceRef).first;
    }

    return resourceIt->second;
}

BindingSlotRef ResourcePlanEncoder::getOrCreateLogicalBindingSlot(Value value, const ResourceKey &resourceKey) {
    auto planIt = _resourcePlan.plannedValues.find(value);
    assert(planIt != _resourcePlan.plannedValues.end());
    const auto &plan = planIt->second;
    auto &encodedValue = _encodedValues[value];

    auto bindingSlotIt = encodedValue.logicalBindingSlots.find(resourceKey);
    if (bindingSlotIt == encodedValue.logicalBindingSlots.end()) {
        const auto bindingIndex = resourceKey.category == ResourceCategory::OUTPUT
                                      ? plan.passthroughOutputBinding.value_or(plan.bindingIndex)
                                      : plan.bindingIndex;
        const auto resource = getOrCreateResource(value, resourceKey);
        const auto slot = _vgfBuilder.getEncoder().AddBindingSlot(bindingIndex, resource);
        bindingSlotIt = encodedValue.logicalBindingSlots.emplace(resourceKey, slot).first;
    }

    return bindingSlotIt->second;
}

BindingSlotRef ResourcePlanEncoder::getOrCreateDescriptorBindingSlot(Value value, const ResourceKey &resourceKey,
                                                                     uint32_t binding) {
    assert(_resourcePlan.plannedValues.contains(value));
    auto &encodedValue = _encodedValues[value];

    const DescriptorBindingKey key = {resourceKey, binding};
    auto bindingSlotIt = encodedValue.descriptorBindingSlots.find(key);
    if (bindingSlotIt == encodedValue.descriptorBindingSlots.end()) {
        bindingSlotIt =
            encodedValue.descriptorBindingSlots
                .emplace(key, _vgfBuilder.getEncoder().AddBindingSlot(binding, getOrCreateResource(value, resourceKey)))
                .first;
    }

    return bindingSlotIt->second;
}

void ResourcePlanEncoder::materializeAttachment(const SegmentAttachment &attachment) {
    const auto bindingSlotRef = getOrCreateLogicalBindingSlot(attachment.value, attachment.resourceKey);
    auto &segmentBindings = attachment.isOutput ? _encodedPlan.segmentOutputBindings[attachment.segmentId]
                                                : _encodedPlan.segmentInputBindings[attachment.segmentId];
    segmentBindings.push_back(bindingSlotRef);

    if (attachment.descriptorSet.has_value() && attachment.descriptorBinding.has_value()) {
        addBindingToDescriptorSet(
            attachment.segmentId, *attachment.descriptorSet,
            getOrCreateDescriptorBindingSlot(attachment.value, attachment.resourceKey, *attachment.descriptorBinding));
    }
}

void ResourcePlanEncoder::materializeBindings() {
    for (auto operand : _resourcePlan.sequenceInputValues) {
        auto planIt = _resourcePlan.plannedValues.find(operand);
        if (planIt == _resourcePlan.plannedValues.end()) {
            continue;
        }
        const auto canonicalResource = getCanonicalResource(planIt->second, ResourceCategory::INPUT);
        if (!canonicalResource.has_value()) {
            continue;
        }
        _encodedPlan.sequenceInputBindings.push_back(getOrCreateLogicalBindingSlot(operand, *canonicalResource));
    }

    if (_encodedPlan.sequenceInputBindings.size() < _resourcePlan.sequenceInputValues.size()) {
        llvm::errs() << "Warning: Sequence module contains unused arguments\n";
    }

    for (const auto &attachment : _resourcePlan.sequenceInputAttachments) {
        materializeAttachment(attachment);
    }
    for (const auto &attachment : _resourcePlan.intermediateAttachments) {
        materializeAttachment(attachment);
    }

    for (auto operand : _resourcePlan.sequenceOutputValues) {
        auto planIt = _resourcePlan.plannedValues.find(operand);
        if (planIt == _resourcePlan.plannedValues.end()) {
            continue;
        }
        const auto canonicalResource = getCanonicalResource(planIt->second, ResourceCategory::OUTPUT);
        if (!canonicalResource.has_value()) {
            continue;
        }
        _encodedPlan.sequenceOutputBindings.push_back(getOrCreateLogicalBindingSlot(operand, *canonicalResource));
    }
    for (const auto &attachment : _resourcePlan.sequenceOutputAttachments) {
        materializeAttachment(attachment);
    }
}

} // namespace mlir::model_converter_passes::detail
