// Headless Ghidra script to extract functions, decompiled code, and CFGs to JSON.
// @category RE-Insight-AI

import java.io.BufferedWriter;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStreamWriter;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

import ghidra.app.decompiler.DecompInterface;
import ghidra.app.decompiler.DecompileOptions;
import ghidra.app.decompiler.DecompileResults;
import ghidra.app.script.GhidraScript;
import ghidra.program.model.address.Address;
import ghidra.program.model.address.AddressIterator;
import ghidra.program.model.block.BasicBlockModel;
import ghidra.program.model.block.CodeBlock;
import ghidra.program.model.block.CodeBlockIterator;
import ghidra.program.model.block.CodeBlockReference;
import ghidra.program.model.block.CodeBlockReferenceIterator;
import ghidra.program.model.listing.Function;
import ghidra.program.model.listing.FunctionIterator;
import ghidra.program.model.listing.InstructionIterator;
import ghidra.program.util.CyclomaticComplexity;

public class ExportBinaryAnalysis extends GhidraScript {

    @Override
    protected void run() throws Exception {
        if (currentProgram == null) {
            printerr("RE-Insight-AI: No current program loaded.");
            return;
        }

        String[] args = getScriptArgs();
        if (args == null || args.length < 1 || args[0] == null || args[0].trim().isEmpty()) {
            printerr("RE-Insight-AI: Output JSON path argument is required.");
            return;
        }

        File outputFile = new File(args[0]);
        File parentDir = outputFile.getParentFile();
        if (parentDir != null && !parentDir.exists()) {
            parentDir.mkdirs();
        }

        DecompInterface decompiler = new DecompInterface();
        DecompileOptions options = new DecompileOptions();
        decompiler.setOptions(options);
        decompiler.toggleCCode(true);
        decompiler.toggleSyntaxTree(false);
        decompiler.setSimplificationStyle("decompile");

        boolean decompilerReady = decompiler.openProgram(currentProgram);
        BasicBlockModel blockModel = new BasicBlockModel(currentProgram);
        CyclomaticComplexity complexityCalc = new CyclomaticComplexity();

        List<Map<String, Object>> functionEntries = new ArrayList<>();
        List<Map<String, Object>> callGraphNodes = new ArrayList<>();
        List<Map<String, Object>> callGraphEdges = new ArrayList<>();

        int totalFunctions = 0;
        int internalFunctions = 0;
        int externalFunctions = 0;
        int thunkFunctions = 0;
        int decompiledCount = 0;
        int totalBasicBlocks = 0;
        int totalCfgEdges = 0;

        try {
            FunctionIterator funcIter = currentProgram.getFunctionManager().getFunctions(true);
            while (funcIter.hasNext() && !monitor.isCancelled()) {
                Function func = funcIter.next();
                totalFunctions++;

                boolean isExternal = func.isExternal();
                boolean isThunk = func.isThunk();
                if (isExternal) {
                    externalFunctions++;
                } else {
                    internalFunctions++;
                }
                if (isThunk) {
                    thunkFunctions++;
                }

                String entryAddr = func.getEntryPoint().toString();
                long funcSize = func.getBody().getNumAddresses();
                String bodyMin = func.getBody().getMinAddress() != null
                        ? func.getBody().getMinAddress().toString()
                        : entryAddr;
                String bodyMax = func.getBody().getMaxAddress() != null
                        ? func.getBody().getMaxAddress().toString()
                        : entryAddr;

                // Decompile non-external functions
                String decompiledCode = "";
                String decompileStatus = "skipped_external";
                if (!isExternal && decompilerReady) {
                    DecompileResults res = decompiler.decompileFunction(func, 30, monitor);
                    if (res != null && res.decompileCompleted() && res.getDecompiledFunction() != null) {
                        String cCode = res.getDecompiledFunction().getC();
                        if (cCode != null && !cCode.trim().isEmpty()) {
                            decompiledCode = cCode;
                            decompileStatus = "success";
                            decompiledCount++;
                        } else {
                            decompileStatus = "empty";
                        }
                    } else {
                        String err = (res != null) ? res.getErrorMessage() : "Unknown decompiler error";
                        decompileStatus = "failed: " + (err != null ? err : "unknown");
                    }
                } else if (!decompilerReady) {
                    decompileStatus = "decompiler_unavailable";
                }

                // Call relationships
                List<Map<String, Object>> calledList = new ArrayList<>();
                Set<Function> calledFuncs = func.getCalledFunctions(monitor);
                for (Function target : calledFuncs) {
                    Map<String, Object> targetInfo = new LinkedHashMap<>();
                    targetInfo.put("name", target.getName());
                    targetInfo.put("address", target.getEntryPoint().toString());
                    targetInfo.put("is_external", target.isExternal());
                    calledList.add(targetInfo);

                    Map<String, Object> cgEdge = new LinkedHashMap<>();
                    cgEdge.put("source", entryAddr);
                    cgEdge.put("source_name", func.getName());
                    cgEdge.put("target", target.getEntryPoint().toString());
                    cgEdge.put("target_name", target.getName());
                    callGraphEdges.add(cgEdge);
                }

                List<Map<String, Object>> callingList = new ArrayList<>();
                Set<Function> callingFuncs = func.getCallingFunctions(monitor);
                for (Function caller : callingFuncs) {
                    Map<String, Object> callerInfo = new LinkedHashMap<>();
                    callerInfo.put("name", caller.getName());
                    callerInfo.put("address", caller.getEntryPoint().toString());
                    callingList.add(callerInfo);
                }

                // Basic-block CFG within function body
                List<Map<String, Object>> basicBlocks = new ArrayList<>();
                List<Map<String, Object>> cfgEdges = new ArrayList<>();
                Set<String> internalBlockIds = new HashSet<>();

                if (!isExternal) {
                    CodeBlockIterator blockIter = blockModel.getCodeBlocksContaining(func.getBody(), monitor);
                    List<CodeBlock> funcBlocks = new ArrayList<>();
                    while (blockIter.hasNext() && !monitor.isCancelled()) {
                        CodeBlock block = blockIter.next();
                        funcBlocks.add(block);
                        internalBlockIds.add(block.getFirstStartAddress().toString());
                    }

                    for (CodeBlock block : funcBlocks) {
                        String blockId = block.getFirstStartAddress().toString();
                        int instrCount = 0;
                        InstructionIterator instrIter = currentProgram.getListing().getInstructions(block, true);
                        while (instrIter.hasNext()) {
                            instrIter.next();
                            instrCount++;
                        }

                        List<String> blockDestinations = new ArrayList<>();
                        CodeBlockReferenceIterator destIter = block.getDestinations(monitor);
                        while (destIter.hasNext()) {
                            CodeBlockReference ref = destIter.next();
                            String destId = ref.getDestinationAddress().toString();
                            String flowType = ref.getFlowType() != null ? ref.getFlowType().toString() : "UNKNOWN";
                            boolean isInternalEdge = internalBlockIds.contains(destId);

                            if (isInternalEdge) {
                                blockDestinations.add(destId);
                                Map<String, Object> edgeMap = new LinkedHashMap<>();
                                edgeMap.put("source", blockId);
                                edgeMap.put("target", destId);
                                edgeMap.put("flow_type", flowType);
                                cfgEdges.add(edgeMap);
                            }
                        }

                        Map<String, Object> blockMap = new LinkedHashMap<>();
                        blockMap.put("id", blockId);
                        blockMap.put("start_address", block.getMinAddress().toString());
                        blockMap.put("end_address", block.getMaxAddress().toString());
                        blockMap.put("size", block.getNumAddresses());
                        blockMap.put("instruction_count", instrCount);
                        blockMap.put("successors", blockDestinations);
                        basicBlocks.add(blockMap);
                    }
                }

                totalBasicBlocks += basicBlocks.size();
                totalCfgEdges += cfgEdges.size();

                int cyclomaticComplexity = 1;
                if (!isExternal) {
                    try {
                        cyclomaticComplexity = complexityCalc.calculateCyclomaticComplexity(func, monitor);
                    } catch (Exception ignored) {
                        cyclomaticComplexity = Math.max(1, cfgEdges.size() - basicBlocks.size() + 2);
                    }
                }

                Map<String, Object> funcMap = new LinkedHashMap<>();
                funcMap.put("name", func.getName());
                funcMap.put("address", entryAddr);
                funcMap.put("body_start", bodyMin);
                funcMap.put("body_end", bodyMax);
                funcMap.put("size", funcSize);
                funcMap.put("signature", func.getPrototypeString(false, false));
                funcMap.put("calling_convention", func.getCallingConventionName());
                funcMap.put("parameter_count", func.getParameterCount());
                funcMap.put("is_thunk", isThunk);
                funcMap.put("is_external", isExternal);
                funcMap.put("decompile_status", decompileStatus);
                funcMap.put("decompiled_code", decompiledCode);
                funcMap.put("cyclomatic_complexity", cyclomaticComplexity);
                funcMap.put("called_functions", calledList);
                funcMap.put("calling_functions", callingList);

                Map<String, Object> cfgMap = new LinkedHashMap<>();
                cfgMap.put("node_count", basicBlocks.size());
                cfgMap.put("edge_count", cfgEdges.size());
                cfgMap.put("basic_blocks", basicBlocks);
                cfgMap.put("edges", cfgEdges);
                funcMap.put("cfg", cfgMap);

                functionEntries.add(funcMap);

                Map<String, Object> cgNode = new LinkedHashMap<>();
                cgNode.put("id", entryAddr);
                cgNode.put("name", func.getName());
                cgNode.put("size", funcSize);
                cgNode.put("is_external", isExternal);
                cgNode.put("is_thunk", isThunk);
                callGraphNodes.add(cgNode);
            }
        } finally {
            decompiler.dispose();
        }

        List<String> entryPoints = new ArrayList<>();
        AddressIterator epIter = currentProgram.getSymbolTable().getExternalEntryPointIterator();
        while (epIter.hasNext()) {
            Address ep = epIter.next();
            entryPoints.add(ep.toString());
        }

        Map<String, Object> programMeta = new LinkedHashMap<>();
        programMeta.put("program_name", currentProgram.getName());
        programMeta.put("executable_format", currentProgram.getExecutableFormat());
        programMeta.put("language_id", currentProgram.getLanguageID().toString());
        programMeta.put("compiler_spec", currentProgram.getCompilerSpec().getCompilerSpecID().toString());
        programMeta.put("image_base", currentProgram.getImageBase().toString());
        programMeta.put("address_size", currentProgram.getAddressFactory().getDefaultAddressSpace().getSize());
        programMeta.put("endian", currentProgram.getLanguage().isBigEndian() ? "big" : "little");
        programMeta.put("entry_points", entryPoints);

        Map<String, Object> summary = new LinkedHashMap<>();
        summary.put("function_count", totalFunctions);
        summary.put("internal_function_count", internalFunctions);
        summary.put("external_function_count", externalFunctions);
        summary.put("thunk_function_count", thunkFunctions);
        summary.put("decompiled_function_count", decompiledCount);
        summary.put("total_basic_blocks", totalBasicBlocks);
        summary.put("total_cfg_edges", totalCfgEdges);

        Map<String, Object> callGraph = new LinkedHashMap<>();
        callGraph.put("node_count", callGraphNodes.size());
        callGraph.put("edge_count", callGraphEdges.size());
        callGraph.put("nodes", callGraphNodes);
        callGraph.put("edges", callGraphEdges);

        Map<String, Object> root = new LinkedHashMap<>();
        root.put("status", "success");
        root.put("program", programMeta);
        root.put("summary", summary);
        root.put("functions", functionEntries);
        root.put("call_graph", callGraph);

        writeJsonFile(outputFile, root);
        println("RE-Insight-AI: Exported Ghidra analysis to " + outputFile.getAbsolutePath());
    }

    private void writeJsonFile(File file, Object data) throws IOException {
        try (BufferedWriter writer = new BufferedWriter(
                new OutputStreamWriter(new FileOutputStream(file), StandardCharsets.UTF_8))) {
            writeJsonValue(writer, data, 0);
            writer.newLine();
        }
    }

    @SuppressWarnings("unchecked")
    private void writeJsonValue(BufferedWriter writer, Object val, int indent) throws IOException {
        if (val == null) {
            writer.write("null");
        } else if (val instanceof Boolean || val instanceof Number) {
            writer.write(val.toString());
        } else if (val instanceof String) {
            writer.write(escapeJsonString((String) val));
        } else if (val instanceof Map) {
            Map<String, Object> map = (Map<String, Object>) val;
            if (map.isEmpty()) {
                writer.write("{}");
                return;
            }
            writer.write("{\n");
            int idx = 0;
            int size = map.size();
            for (Map.Entry<String, Object> entry : map.entrySet()) {
                writeIndent(writer, indent + 2);
                writer.write(escapeJsonString(entry.getKey()));
                writer.write(": ");
                writeJsonValue(writer, entry.getValue(), indent + 2);
                if (idx < size - 1) {
                    writer.write(",");
                }
                writer.write("\n");
                idx++;
            }
            writeIndent(writer, indent);
            writer.write("}");
        } else if (val instanceof List) {
            List<Object> list = (List<Object>) val;
            if (list.isEmpty()) {
                writer.write("[]");
                return;
            }
            writer.write("[\n");
            int size = list.size();
            for (int i = 0; i < size; i++) {
                writeIndent(writer, indent + 2);
                writeJsonValue(writer, list.get(i), indent + 2);
                if (i < size - 1) {
                    writer.write(",");
                }
                writer.write("\n");
            }
            writeIndent(writer, indent);
            writer.write("]");
        } else {
            writer.write(escapeJsonString(val.toString()));
        }
    }

    private void writeIndent(BufferedWriter writer, int spaces) throws IOException {
        for (int i = 0; i < spaces; i++) {
            writer.write(' ');
        }
    }

    private String escapeJsonString(String s) {
        StringBuilder sb = new StringBuilder(s.length() + 16);
        sb.append('"');
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            switch (c) {
                case '"':
                    sb.append("\\\"");
                    break;
                case '\\':
                    sb.append("\\\\");
                    break;
                case '\b':
                    sb.append("\\b");
                    break;
                case '\f':
                    sb.append("\\f");
                    break;
                case '\n':
                    sb.append("\\n");
                    break;
                case '\r':
                    sb.append("\\r");
                    break;
                case '\t':
                    sb.append("\\t");
                    break;
                default:
                    if (c < 0x20) {
                        sb.append(String.format("\\u%04x", (int) c));
                    } else {
                        sb.append(c);
                    }
            }
        }
        sb.append('"');
        return sb.toString();
    }
}
