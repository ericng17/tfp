import asyncio
from ultralytics.data.converter import convert_ndjson_to_yolo

yaml_path = asyncio.run(
    convert_ndjson_to_yolo(
        "data/hcm-traffic-train(1).ndjson",
        output_path="datasets",
        fraction=1.0,
    )
)

print("Đã tải dataset:", yaml_path)