#!/usr/bin/env python3
"""Create a tiny COCO annotation file for a real-data training smoke test."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('data/UIIS/UDW'))
    parser.add_argument('--count', type=int, default=2)
    args = parser.parse_args()
    source = args.root / 'annotations/train.json'
    target = args.root / 'annotations/train_debug.json'
    payload = json.loads(source.read_text(encoding='utf-8'))
    images = sorted(payload['images'], key=lambda item: item['id'])[:args.count]
    image_ids = {item['id'] for item in images}
    payload['images'] = images
    payload['annotations'] = [ann for ann in payload['annotations'] if ann['image_id'] in image_ids]
    target.write_text(json.dumps(payload), encoding='utf-8')
    missing = [image['file_name'] for image in images if not (args.root / 'train' / image['file_name']).is_file()]
    if missing:
        raise FileNotFoundError(f'{len(missing)} image(s) referenced by the debug annotation are missing: {missing[:3]}')
    print(f'Wrote {target}: {len(images)} images, {len(payload["annotations"])} annotations')


if __name__ == '__main__':
    main()
