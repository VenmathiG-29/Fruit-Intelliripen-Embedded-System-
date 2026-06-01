import json
import os
import glob

def convert_labelme_to_yolo(json_path, output_txt_path):
    with open(json_path, 'r') as f:
        data = json.load(f)

    image_width = data['imageWidth']
    image_height = data['imageHeight']
    shapes = data['shapes']

    yolo_lines = []
    for shape in shapes:
        label = shape['label']
        points = shape['points']

        # Compute bounding box from polygon points
        x_coords = [p[0] for p in points]
        y_coords = [p[1] for p in points]
        x_min = min(x_coords)
        x_max = max(x_coords)
        y_min = min(y_coords)
        y_max = max(y_coords)

        # Normalize
        x_center = (x_min + x_max) / 2 / image_width
        y_center = (y_min + y_max) / 2 / image_height
        width = (x_max - x_min) / image_width
        height = (y_max - y_min) / image_height

        # Class ID: 0 for waxed, 1 for non_waxed
        class_id = 0 if label == 'waxed' else 1

        yolo_lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")

    with open(output_txt_path, 'w') as f:
        f.write('\n'.join(yolo_lines))

# Process all JSON files
for cls in ['waxed', 'non_waxed']:
    json_files = glob.glob(f"datasets/labels/{cls}/*.json")
    for json_file in json_files:
        txt_file = json_file.replace('.json', '.txt')
        convert_labelme_to_yolo(json_file, txt_file)
        print(f"Converted {json_file} to {txt_file}")
