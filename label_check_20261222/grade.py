"""Blind grading, one key per response: c correct, w wrong, u unclear, b back one, q quit.
Saves after every key and resumes. When all are done it prints agreement with the AI grades."""
import csv, json, os, sys, termios, textwrap, tty
HERE = os.path.dirname(os.path.abspath(__file__))
SHEET, OUT, AI = (os.path.join(HERE, f) for f in ("sheet_mine.jsonl", "my_grades.csv", "ai_grades_do_not_open.csv"))

def load(path):
    return {r["id"]: r["grade"] for r in csv.DictReader(open(path))} if os.path.exists(path) else {}   # last row wins

def save(i, g):
    new = not os.path.exists(OUT)
    with open(OUT, "a", newline="") as f:
        w = csv.writer(f)
        if new: w.writerow(["id", "grade"])
        w.writerow([i, g]); f.flush(); os.fsync(f.fileno())

def key():
    fd = sys.stdin.fileno(); old = termios.tcgetattr(fd)
    try: tty.setcbreak(fd); return os.read(fd, 1).decode(errors='ignore').lower() or 'q'   # end of input = quit
    finally: termios.tcsetattr(fd, termios.TCSADRAIN, old)

def show(r):
    wrap = lambda t: "\n".join(textwrap.fill(l, 100) if l.strip() else "" for l in t.splitlines())
    print(f"QUESTION\n{wrap(r['question'])}\n\nREFERENCE ANSWER: {r['reference']}\n\nRESPONSE\n{wrap(r['response'])}\n")

def compare(rows, mine):
    if not os.path.exists(AI): print("All graded. AI grades are not ready yet; run this again later."); return
    ai = load(AI); bad = [r for r in rows if mine[r["id"]] != ai.get(r["id"])]
    n = len(rows) - len(bad)
    print(f"\nAGREEMENT: {n} of {len(rows)} (bar: 33)")
    print("Bar met: AI grades stand for the rest; you settle mismatches and every u." if n >= 33 else "Below the bar: you grade all 140.")
    for r in bad:
        print("\n" + "=" * 100 + f"\nMISMATCH {r['id']}: you {mine[r['id']]}, AI {ai.get(r['id'])}\n"); show(r)

def main():
    rows = [json.loads(l) for l in open(SHEET)]; mine = load(OUT)
    pos = next((k for k, r in enumerate(rows) if r["id"] not in mine), len(rows))
    while pos < len(rows):
        r = rows[pos]; print("\033[2J\033[H", end=""); print(f"{r['id']}   {pos + 1} of {len(rows)}\n"); show(r)
        print("Does its final conclusion match the reference?  c correct / w wrong / u unclear / b back / q quit")
        k = key()
        while k not in tuple("cwubq"): k = key()
        if k == "q": print("Saved. Run the same command to resume."); return
        if k == "b": pos = max(0, pos - 1); continue
        save(r["id"], k); mine[r["id"]] = k; pos += 1
    compare(rows, mine)

if __name__ == "__main__": main()
