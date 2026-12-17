# Match memory by the returned identity, not buffer order or specific ID values.
if .status != "native_executed" then error("native execution did not complete") else . end
| .execution as $execution
| if ($execution.buffers | length) != ([$execution.values[] | select(.kind == "mem")] | length)
  then error("unexpected output buffer count") else . end
| [$execution.values[] |
    if .kind == "mem" then
      . as $value
      | [$execution.buffers[] | select(.identity == $value.identity)] as $buffers
      | if ($buffers | length) != 1 then error("missing or duplicate output buffer")
        elif ($buffers[0].bytes | length) != $value.byte_length then error("output byte length mismatch")
        else {kind: "mem", bytes: $buffers[0].bytes} end
    else . end]
| if . == $expected[0] then true else error("output values differ from expected fixture") end
