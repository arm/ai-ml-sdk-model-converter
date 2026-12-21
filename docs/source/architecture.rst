.. _model-converter-architecture:

Model Converter architecture
============================

Model Converter converts a Tensor Operator Set Architecture (TOSA) model into
a VGF file. Model Converter combines LLVM and Multi-Level Intermediate
Representation (MLIR) transformations with Software Development Kit (SDK)
passes. These passes describe the execution sequence and connect its resources.
The passes use VGF Library to package the modules and constants.

An application uses a runtime to load the file and prepare Vulkan® execution.

Ordinary TOSA operations are lowered to the SPIR-V™ graph/TOSA representation.
These operations remain graph operations in the VGF file. The runtime's Vulkan®
implementation provides compute execution and can include the Emulation Layer.
Models can also contain explicitly supplied custom compute shaders. Model
Converter represents these shaders as separate compute segments.

.. contents:: On this page
   :local:
   :depth: 2

Inputs and deployment boundary
------------------------------

Frameworks export models to TOSA before conversion begins. Training and
framework-to-TOSA conversion happen outside Model Converter. Model Converter
accepts the following input formats:

- TOSA FlatBuffers, which TOSA Tools deserializes into MLIR.
- TOSA MLIR in textual or bytecode form, which the MLIR parser reads.

Both input paths produce an MLIR module containing functions with TOSA
operations. The same pass pipeline processes both forms of input.

VGF stores an ordered sequence of segments and their graph or compute modules,
along with resource and binding metadata and any constant data.
Compute modules can contain SPIR-V™ binaries, OpenGL Shading Language (GLSL)
source, High-Level Shading Language (HLSL) source, or placeholders. The
application supplies shader implementations for placeholders. Embedded source
shaders are supported only in compute modules and require a runtime compiler
backend for the shader language. Model Converter records code, when present,
and execution metadata in VGF.

The application connects model inputs and outputs to its data and uses the
runtime to manage Vulkan® execution. The runtime manages execution resources,
creates Vulkan® pipelines, and records commands. With Workload Library,
``PreparedExecution::run()`` records and submits commands.
``PreparedExecution::record()`` records commands into a command buffer that the
application submits.

The ``--tosa-flatbuffer`` option selects an alternative output path. The output
format depends on whether you also specify a schema:

- If you specify ``--tosa-flatbuffer`` with ``--tosa-flatbuffer-schema``,
  TOSA Tools serializes the TOSA representation as JSON.
- If you specify ``--tosa-flatbuffer`` without ``--tosa-flatbuffer-schema``,
  TOSA Tools produces a binary FlatBuffer.

Both TOSA output forms use the common normalization and narrowing stages,
which can change the input representation and types. Conversion stops before
graph-constant marking, partitioning, graph lowering, and VGF packaging.
See :doc:`usage` for invocation and options.

Conversion pipeline
-------------------

``Compiler`` owns the MLIR context, dialect registry, and pass manager. It
performs the following steps:

1. Registers the Func, TOSA, SPIR-V™, and converter-specific VGF dialects.
2. Constructs the pipeline from the command-line options.
3. Parses the input.
4. Runs the passes.

The command-line driver enables pass verification. Parsing or pass failure
causes conversion to fail.

.. figure:: assets/diagrams/conversion-pipeline.svg
   :name: mc-conversion-pipeline
   :align: center
   :alt: TOSA input enters common preparation, then branches to TOSA Tools
         output or VGF preparation, partitioning, upstream LLVM/MLIR graph
         lowering with downstream experimental changes, and VGF Library
         encoding.
   :width: 577.3828125px

   Model Converter assembles the conversion pipeline from upstream LLVM/MLIR
   passes, SDK passes, and downstream experimental lowering changes.

Input preparation
^^^^^^^^^^^^^^^^^

The common pipeline normalizes integer types to signless MLIR integers and
inlines dense-resource attributes. When you specify ``--require-static-shape``,
Model Converter checks tensor shapes before canonicalization. The check
requires ranked tensors whose dimensions have statically known positive
values. It covers tensors in function signatures, operation operands and
results, and region arguments.

Canonicalization simplifies functions before type narrowing. After narrowing,
canonicalization simplifies casts and operations. LLVM/MLIR provides integer
normalization, canonicalization, and the TOSA narrowing passes. Model
Converter supplies resource inlining and the optional shape check.

The common pipeline performs the type narrowing shown in the following table.

.. list-table:: Type narrowing conversions
   :header-rows: 1

   * - Conversion
     - Meaning
     - Behavior
   * - I64 to I32
     - 64-bit to 32-bit integer
     - Includes function boundaries
   * - F64 to F32
     - 64-bit to 32-bit floating-point
     - Includes function boundaries
   * - F32 to F16
     - 32-bit to 16-bit floating-point
     - Optional. The selected mode determines changes to input, output,
       and accumulator types.

Narrowing can reduce numeric range and precision. See :doc:`usage` for the
narrowing modes and their options.

Sequence construction
^^^^^^^^^^^^^^^^^^^^^

For VGF output, the converter first records integer signedness information that
the eventual resource interfaces need. The TOSA layerwise constant-folding
pass from LLVM/MLIR simplifies constant expressions. The LLVM/MLIR
graph-constant marking pass then assigns graph-constant IDs to constants with
data stored separately from the graph module.

The marking pass runs before partitioning so that cloned constants retain
their IDs across graph segments.

The partitioning passes represent execution through the VGF dialect. A
``vgf.sequence`` contains graph or compute ``vgf.segment`` operations and their
invocations. These constructs map to the VGF file as follows:

.. list-table::
   :header-rows: 1

   * - VGF dialect construct
     - VGF file representation
   * - Sequence
     - Model Sequence Table.
   * - Segments and their invocations
     - Segment invocations become ordered ``SegmentInfo`` records that
       reference graph or compute modules in the Module Table.

       * Graph segments retain TOSA functions for lowering.
       * Compute segments contain shader placeholders with interface
         metadata and optional shader code.

Values between segment invocations describe the dependencies that become VGF
resource bindings. See :doc:`vkcustomshader-conversion` for the custom shader
requirements and :doc:`vkshader-custom-op-encoding` for the attributes.

After partitioning, SDK passes detect supported constant sparsity, encode graph
constant data, and assign attributes describing the graph's application binary
interface (ABI). Constant encoding and final serialization share a
``VGFBuilder``, which retains the VGF Library encoder and the mapping from
graph-constant IDs to encoded constants.

LLVM/MLIR graph lowering and finalization
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The upstream ``TosaToSPIRVTosa`` pass wraps graph functions in ``spirv.module``
and ``spirv.ARM.Graph``, converts tensor and shape types to SPIR-V™ ARM tensor
types, and rewrites supported TOSA operations to ``spirv.Tosa.*`` operations.
Marked constants become ``spirv.ARM.GraphConstant`` references. Inline constants
remain in the module. Conversion preserves explicit graph interface bindings.
Target-environment legality rules and conversion patterns determine which
input operations and types Model Converter can lower.

TOSA custom operations that reach graph lowering use the
``spirv.ExperimentalML.Call`` conversion path only when their domain has an
explicit opcode mapping. The option depends on the domain:

- For the reserved ``com.arm.bespoke`` domain, use ``--enable-bespoke`` to
  select opcode ``0``.
- For other domains, specify ``--custom-op-domain-to-opcode=<domain>:<opcode>``.

Conversion fails if an unmapped custom operation reaches graph lowering.

Custom Vulkan® shader operations follow a separate path. Model Converter
partitions them into compute segments before graph lowering. See :doc:`usage`
for the domain-mapping options.

Within each resulting SPIR-V™ module, LLVM/MLIR optionally converts splat
composite constants to replicated composites. It then lowers interface ABI
attributes to graph entry-point interfaces and infers the required version,
capabilities, and extensions. Its SPIR-V™ serializer produces graph module
binaries for VGF.

The converter chooses and orders these upstream passes alongside its own
passes. Model Converter includes the experimental lowering changes in the
downstream ``patches/llvm.patch`` file, including support for block-scaled
tensor types and new TOSA instruction-set requirements. When building LLVM
from source, ``MODEL_CONVERTER_APPLY_LLVM_PATCH`` enables patch application
by default.
A build that uses an LLVM dependency with the changes already applied can use
that dependency directly. The plan is to upstream the experimental changes
once all required Vulkan® and SPIR-V™ extensions are public.

With these changes, each graph module selects the earliest registered TOSA
instruction-set revision that supports its operations and types. Ordinary
graphs can use ``TOSA.001000.1``. Some combinations require the experimental
``TOSA.1x.1``, such as mixed F16/F32 ``CONV2D``. Modules without TOSA operations
omit the TOSA import. For VGF output, ``--target-tosa-version`` sets the maximum
permitted TOSA import revision. If a module requires a newer revision,
conversion fails before Model Converter writes the VGF file. Executing a
generated module requires runtime support for its selected import, operations,
and types.

Resource planning and emission
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The converter's final serialization pass plans sequence inputs, intermediates,
and outputs, including the resource views and alias relationships needed across
graph and compute segments. It maps these values to resource and binding
records, collects graph-constant references, and adds module and segment
records through VGF Library's encoder. Graph module bindings and VGF resource
metadata describe the same interfaces.

For the experimental block-scaled path, the converter encodes one VGF resource
with a value format and separate block and scale metadata. Block-scaled graph
constant data contains packed values followed by E8M0 scales. Model Converter
rejects the following:

- Sparse block-scaled graph constants.
- Block-scaled alias groups whose views have incompatible scaled metadata,
  contain a constant, or mix tensor and image resources.
- Block-scaled resources shared between graph and compute segments.

Compatible tensor views of one block-scaled value share an alias group and
carry the same value format, scale format, and block shape.

A compute segment that uses a block-scaled resource requires a
``VK_DESCRIPTOR_TYPE_TENSOR_ARM`` descriptor and a Vulkan® format that matches
the tensor's underlying value type.

VGF Library owns binary container encoding and writing. Model Converter
translates its MLIR sequence into VGF records and selects the modules,
bindings, and constants to encode. After encoder finalization, the
serialization pass uses VGF Library to write the VGF file.
