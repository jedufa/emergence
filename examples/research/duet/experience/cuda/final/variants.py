"""Each build is a separate executable. Keep the stream all control unchanged."""
def flags(blocks, *features):
    return ("-DSTREAM_ALLELES", "-DSTREAM_WEATHER", f"-DSPRINT_MIN_BLOCKS={blocks}",
            *("-DFINAL_"+s for s in features))

VARIANTS = {
    "compact": flags(3, "DEVICE_BOARD", "BIRTH", "ROLL"),
    "four": flags(4, "DEVICE_BOARD", "BIRTH", "ROLL"),
    "local4": flags(4, "PRIVATE", "BIRTH", "ROLL"),
    "resident": flags(3, "PRIVATE", "LOCAL_OCC"),
    "inherit": flags(3, "PRIVATE", "LOCAL_OCC", "BIRTH"),
    "alarm": flags(3, "PRIVATE", "LOCAL_OCC", "BIRTH", "SPOIL"),
    "indexed": flags(3, "PRIVATE", "LOCAL_OCC", "BIRTH", "SPOIL", "RANK"),
    "split": flags(3, "MIX", "BIRTH"),
    "wide": flags(2, "LOCAL_OCC", "BIRTH"),
    "frame": flags(2, "LOCAL_OCC", "BIRTH", "FRAME"),
    "rank": flags(2, "LOCAL_OCC", "BIRTH", "FRAME", "RANK"),
    "forecast": flags(2, "LOCAL_OCC", "BIRTH", "FRAME", "PRIVATE", "SPOIL"),
    "pinned": flags(2, "LOCAL_OCC", "BIRTH", "FRAME", "PIN"),
    "ledger": flags(3, "LOCAL_OCC", "BIRTH", "PRIVATE", "SPOIL", "RANK", "TOTALS"),
    "fused": flags(2, "LOCAL_OCC", "BIRTH", "FRAME", "PRIVATE", "SPOIL", "RANK", "TOTALS"),
    "reuse4": flags(4, "PRIVATE", "BIRTH", "ROLL", "LOCAL_OCC", "REUSE"),
    "chip4": flags(4, "DEVICE_BOARD", "BIRTH", "ROLL", "LOCAL_OCC", "REUSE"),
    "reuse": flags(3, "PRIVATE", "BIRTH", "LOCAL_OCC", "REUSE", "SPOIL", "TOTALS", "RANK"),
    "vector4": flags(4, "PRIVATE", "BIRTH", "ROLL", "LOCAL_OCC", "REUSE", "VECTOR"),
    "vector": flags(3, "PRIVATE", "LOCAL_OCC", "BIRTH", "SPOIL", "RANK", "TOTALS", "VECTOR"),
    "vector2": flags(2, "LOCAL_OCC", "BIRTH", "FRAME", "PRIVATE", "SPOIL", "RANK", "TOTALS", "VECTOR"),
}
