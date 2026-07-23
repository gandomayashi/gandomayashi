import base64, argparse, os

def main():
    parser = argparse.ArgumentParser(description="Assemble the self-contained dashboard.html from data.json")
    parser.add_argument("--data-json", default="./out/data.json")
    parser.add_argument("--template", default="./template.html")
    parser.add_argument("--builders", default="./builders.js")
    parser.add_argument("--out", default="./dashboard.html")
    args = parser.parse_args()

    with open(args.data_json, "rb") as f:
        data_b64 = base64.b64encode(f.read()).decode("ascii")
    with open(args.template, "r", encoding="utf-8") as f:
        tmpl = f.read()
    with open(args.builders, "r", encoding="utf-8") as f:
        builders = f.read()

    html = tmpl.replace("__DATA_B64__", data_b64).replace("__PAGE_BUILDERS__", builders)

    with open(args.out, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"Wrote {args.out} ({len(html)/1024:.1f} KB)")

if __name__ == "__main__":
    main()
