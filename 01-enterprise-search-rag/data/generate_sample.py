"""Generate a small, fully fictional multi-source corpus ("Lumora Labs") + labelled QA set.

It mirrors what Enterprise RAG benchmarks test: the same fact scattered across Slack,
Jira, Confluence and email; exact-ID lookups; paraphrases; outdated vs. current policy;
ACL-restricted docs; multi-hop questions; and unanswerable questions.

    python data/generate_sample.py          -> data/sample/corpus.jsonl, data/sample/qa.jsonl
"""
import json
import random
from pathlib import Path

OUT = Path(__file__).parent / "sample"

CORPUS = [
    # ---------------- Confluence (wikis) ----------------
    {"source": "confluence", "id": "conf-vpn", "space": "IT", "title": "VPN Access Guide",
     "author": "it-team", "updated": "2025-03-02", "url": "https://wiki.lumora.example/IT/vpn",
     "body": "All remote employees must connect through the Lumora VPN using the WireGuard client.\n\n"
             "To request access, open a ticket in the IT Jira project with the label vpn-access. "
             "Your manager must approve the ticket. Access is usually granted within one business day.\n\n"
             "The VPN gateway address is vpn.lumora.example on port 51820. "
             "Split tunnelling is disabled for security reasons."},
    {"source": "confluence", "id": "conf-pto-2024", "space": "HR", "title": "PTO Policy (2024)",
     "author": "hr-team", "updated": "2024-01-10", "url": "https://wiki.lumora.example/HR/pto-2024",
     "body": "Full-time employees receive 15 days of paid time off per year. "
             "Unused PTO up to 5 days can be carried over to the next year. "
             "Requests must be submitted in Workday at least two weeks in advance."},
    {"source": "confluence", "id": "conf-oncall", "space": "ENG", "title": "On-call Runbook",
     "author": "sre-team", "updated": "2025-06-18", "url": "https://wiki.lumora.example/ENG/oncall",
     "body": "The primary on-call engineer must acknowledge a PagerDuty page within 5 minutes. "
             "If not acknowledged, the page escalates to the secondary after 10 minutes and to the "
             "engineering manager after 20 minutes.\n\n"
             "Sev-1 incidents require opening an incident channel named inc-<date>-<short-name> "
             "and posting updates every 30 minutes. A blameless postmortem is due within 5 business days."},
    {"source": "confluence", "id": "conf-deploy", "space": "ENG", "title": "Deployment Process",
     "author": "platform-team", "updated": "2025-05-01", "url": "https://wiki.lumora.example/ENG/deploy",
     "body": "Production deploys go through the Argo CD pipeline. Every change needs one approving code review "
             "and a green CI run. Deploys are frozen on Fridays after 2pm Pacific and during the December "
             "code freeze. Rollbacks are done with the argo rollback command and must be announced in #deploys."},
    {"source": "confluence", "id": "conf-laptop", "space": "IT", "title": "Hardware & Laptop Requests",
     "author": "it-team", "updated": "2025-02-11", "url": "https://wiki.lumora.example/IT/hardware",
     "body": "New hires receive a 14-inch MacBook Pro by default. Engineers may request the 16-inch model. "
             "To get a replacement or upgraded machine, file a request in the ServiceDesk portal under "
             "Hardware. Laptops are refreshed every three years."},
    {"source": "confluence", "id": "conf-expense", "space": "FIN", "title": "Travel & Expense Policy",
     "author": "finance-team", "updated": "2025-04-07", "url": "https://wiki.lumora.example/FIN/expenses",
     "body": "Submit expenses in Expensify within 30 days of purchase. Meals while travelling are reimbursed "
             "up to 75 USD per day. Flights over 6 hours may be booked in premium economy. "
             "Receipts are required for any item above 25 USD."},
    {"source": "confluence", "id": "conf-salary-bands", "space": "HR", "title": "Engineering Salary Bands 2025",
     "author": "hr-team", "updated": "2025-01-15", "url": "https://wiki.lumora.example/HR/bands",
     "allowed_groups": ["hr", "leadership"],
     "body": "Senior Software Engineer (L5) base salary band is 185,000 to 225,000 USD. "
             "Staff Engineer (L6) band is 225,000 to 270,000 USD. Bands are reviewed every January."},
    {"source": "confluence", "id": "conf-data-retention", "space": "SEC", "title": "Data Retention Standard",
     "author": "security-team", "updated": "2025-07-01", "url": "https://wiki.lumora.example/SEC/retention",
     "body": "Customer logs are retained for 90 days and then deleted automatically. "
             "Audit logs are retained for 7 years. Backups are encrypted with AES-256 and stored in two regions."},

    # ---------------- Jira (tickets) ----------------
    {"source": "jira", "id": "jira-ops-1423", "key": "OPS-1423", "summary": "Checkout API p99 latency spike",
     "status": "Done", "reporter": "maya.r", "created": "2025-08-04",
     "url": "https://jira.lumora.example/browse/OPS-1423",
     "description": "Checkout API p99 latency jumped from 300ms to 2.4s after the 3.18 release.",
     "comments": [
         {"author": "dev.k", "body": "Root cause: the new fraud-check call was synchronous and had no timeout."},
         {"author": "maya.r", "body": "Fix: made fraud-check async with a 150ms timeout and a circuit breaker. "
                                      "p99 back to 310ms. Closing."}]},
    {"source": "jira", "id": "jira-it-882", "key": "IT-882", "summary": "VPN access for contractor onboarding",
     "status": "Done", "reporter": "sam.t", "created": "2025-03-20",
     "url": "https://jira.lumora.example/browse/IT-882",
     "description": "Contractors need VPN too. Label vpn-access added.",
     "comments": [{"author": "it.bot", "body": "Contractor VPN accounts expire automatically after 90 days and must be renewed by the sponsor."}]},
    {"source": "jira", "id": "jira-sec-77", "key": "SEC-77", "summary": "Rotate SAML signing certificate",
     "status": "In Progress", "reporter": "lee.w", "created": "2025-09-12",
     "url": "https://jira.lumora.example/browse/SEC-77",
     "description": "The Okta SAML signing certificate expires on 2025-11-30. "
                    "Rotation is scheduled for 2025-11-15 during the Saturday maintenance window.",
     "comments": [{"author": "lee.w", "body": "Apps using SAML must re-download the IdP metadata after rotation."}]},
    {"source": "jira", "id": "jira-data-310", "key": "DATA-310", "summary": "Nightly ETL job failing with OOM",
     "status": "Done", "reporter": "priya.n", "created": "2025-07-22",
     "url": "https://jira.lumora.example/browse/DATA-310",
     "description": "The orders_daily Spark job fails with java.lang.OutOfMemoryError on the executor.",
     "comments": [{"author": "priya.n", "body": "Increased executor memory to 8g and repartitioned by order_date to 400 partitions. Job is stable."}]},

    # ---------------- Slack (threads) ----------------
    {"source": "slack", "id": "slack-it-1", "channel": "it-help", "ts": "2025-04-02",
     "url": "https://lumora.slack.example/archives/it-help/p1",
     "messages": [
         {"user": "jordan", "text": "How do I get a new laptop? Mine keeps overheating."},
         {"user": "it-alex", "text": "Open a ServiceDesk request under Hardware, we usually ship replacements in 3 business days."}]},
    {"source": "slack", "id": "slack-eng-1", "channel": "eng-general", "ts": "2025-08-05",
     "url": "https://lumora.slack.example/archives/eng-general/p2",
     "messages": [
         {"user": "maya.r", "text": "Heads up: checkout latency incident is resolved, see OPS-1423."},
         {"user": "chris", "text": "Should we add timeouts to all downstream calls?"},
         {"user": "maya.r", "text": "Yes. New rule: every outbound HTTP call from checkout needs an explicit timeout under 200ms."}]},
    {"source": "slack", "id": "slack-deploys-1", "channel": "deploys", "ts": "2025-11-28",
     "url": "https://lumora.slack.example/archives/deploys/p3",
     "messages": [
         {"user": "platform-bot", "text": "Reminder: December code freeze runs from December 15 to January 5."},
         {"user": "ana", "text": "Do hotfixes need approval during the freeze?"},
         {"user": "platform-lead", "text": "Yes, hotfixes during the freeze need sign-off from a director plus the on-call SRE."}]},
    {"source": "slack", "id": "slack-random-1", "channel": "random", "ts": "2025-06-01",
     "url": "https://lumora.slack.example/archives/random/p4",
     "messages": [
         {"user": "tess", "text": "Anyone up for the hiking trip on Saturday?"},
         {"user": "omar", "text": "Count me in, bringing snacks."}]},
    {"source": "slack", "id": "slack-wifi-1", "channel": "office-sf", "ts": "2025-05-14",
     "url": "https://lumora.slack.example/archives/office-sf/p5",
     "messages": [
         {"user": "kim", "text": "What's the guest wifi in the SF office?"},
         {"user": "office-mgr", "text": "Guest network is Lumora-Guest, password rotates weekly and is posted at reception."}]},

    # ---------------- Email ----------------
    {"source": "email", "id": "email-pto-2025", "from": "hr@lumora.example", "to": ["all@lumora.example"],
     "subject": "Updated PTO policy for 2025", "date": "2025-01-03",
     "url": "https://mail.lumora.example/msg/pto-2025",
     "body": "Hi all, starting January 1 2025 full-time employees receive 20 days of paid time off per year, "
             "up from 15. Carry-over is now capped at 10 days. The PTO wiki page will be updated soon. - People Team"},
    {"source": "email", "id": "email-benefits", "from": "benefits@lumora.example", "to": ["all@lumora.example"],
     "subject": "Open enrollment reminder", "date": "2025-10-20",
     "url": "https://mail.lumora.example/msg/benefits",
     "body": "Open enrollment for health benefits closes on November 15. "
             "The 401k match is 4 percent of salary and vests immediately."},
    {"source": "email", "id": "email-reorg", "from": "ceo@lumora.example", "to": ["leadership@lumora.example"],
     "subject": "Confidential: Q1 reorg plan", "date": "2025-11-02", "allowed_groups": ["leadership"],
     "url": "https://mail.lumora.example/msg/reorg",
     "body": "We will merge the Data Platform and ML Infra teams into one AI Platform org on February 1. "
             "Priya will lead the combined team."},
    {"source": "email", "id": "email-sec-phish", "from": "security@lumora.example", "to": ["all@lumora.example"],
     "subject": "Phishing report process", "date": "2025-06-09",
     "url": "https://mail.lumora.example/msg/phish",
     "body": "If you receive a suspicious email, use the Report Phish button in Gmail. "
             "Do not forward it. Security responds to reports within 1 hour during business hours."},
    # duplicate forward of the phishing email (tests dedupe)
    {"source": "email", "id": "email-sec-phish-fwd", "from": "security@lumora.example", "to": ["all@lumora.example"],
     "subject": "Phishing report process", "date": "2025-06-09",
     "url": "https://mail.lumora.example/msg/phish-fwd",
     "body": "If you receive a suspicious email, use the Report Phish button in Gmail. "
             "Do not forward it. Security responds to reports within 1 hour during business hours."},
]

# gold_doc_ids = documents that contain the evidence. Empty list = unanswerable (system should refuse).
# tags let us slice metrics: exact_id / paraphrase / conflict / acl / multi_hop / unanswerable.
QA = [
    {"q": "How do I request VPN access?", "gold": ["conf-vpn"], "answer": "ticket IT Jira label vpn-access manager approve", "tags": ["lookup"]},
    {"q": "What port does the VPN gateway use?", "gold": ["conf-vpn"], "answer": "51820", "tags": ["lookup"]},
    {"q": "When do contractor VPN accounts expire?", "gold": ["jira-it-882"], "answer": "90 days", "tags": ["lookup"]},
    {"q": "What was the root cause of OPS-1423?", "gold": ["jira-ops-1423"], "answer": "fraud-check synchronous no timeout", "tags": ["exact_id"]},
    {"q": "How was the checkout p99 latency spike fixed?", "gold": ["jira-ops-1423"], "answer": "async 150ms timeout circuit breaker", "tags": ["lookup"]},
    {"q": "What timeout rule applies to outbound calls from checkout?", "gold": ["slack-eng-1"], "answer": "under 200ms", "tags": ["lookup"]},
    {"q": "My laptop keeps overheating, how do I get a replacement?", "gold": ["conf-laptop", "slack-it-1"], "answer": "ServiceDesk Hardware", "tags": ["paraphrase"]},
    {"q": "How often are laptops refreshed?", "gold": ["conf-laptop"], "answer": "three years", "tags": ["lookup"]},
    {"q": "How many PTO days do full-time employees get?", "gold": ["email-pto-2025"], "answer": "20 days", "tags": ["conflict"]},
    {"q": "How many unused vacation days can I carry over?", "gold": ["email-pto-2025"], "answer": "10 days", "tags": ["conflict", "paraphrase"]},
    {"q": "How fast must the primary on-call acknowledge a page?", "gold": ["conf-oncall"], "answer": "5 minutes", "tags": ["lookup"]},
    {"q": "When is the postmortem due after a Sev-1 incident?", "gold": ["conf-oncall"], "answer": "5 business days", "tags": ["lookup"]},
    {"q": "Can I deploy to production on Friday afternoon?", "gold": ["conf-deploy"], "answer": "frozen Fridays after 2pm", "tags": ["paraphrase"]},
    {"q": "When does the December code freeze start and end?", "gold": ["slack-deploys-1"], "answer": "December 15 January 5", "tags": ["lookup"]},
    {"q": "Who must approve a hotfix during the code freeze?", "gold": ["slack-deploys-1"], "answer": "director on-call SRE", "tags": ["lookup"]},
    {"q": "What is the daily meal limit when travelling?", "gold": ["conf-expense"], "answer": "75 USD", "tags": ["lookup"]},
    {"q": "When does the SAML signing certificate expire?", "gold": ["jira-sec-77"], "answer": "2025-11-30", "tags": ["exact_id"]},
    {"q": "How was the DATA-310 ETL out of memory error fixed?", "gold": ["jira-data-310"], "answer": "executor memory 8g repartitioned 400", "tags": ["exact_id"]},
    {"q": "How long are customer logs kept?", "gold": ["conf-data-retention"], "answer": "90 days", "tags": ["lookup"]},
    {"q": "What is the 401k match?", "gold": ["email-benefits"], "answer": "4 percent", "tags": ["lookup"]},
    {"q": "How do I report a phishing email?", "gold": ["email-sec-phish"], "answer": "Report Phish button", "tags": ["lookup"]},
    {"q": "Checkout latency incident: what was the cause and what new timeout rule came out of it?",
     "gold": ["jira-ops-1423", "slack-eng-1"], "answer": "fraud-check 200ms", "tags": ["multi_hop"]},
    {"q": "What is the salary band for a Senior Software Engineer?", "gold": ["conf-salary-bands"], "answer": "185,000 225,000",
     "tags": ["acl"], "user_groups": ["hr"]},
    {"q": "What is the salary band for a Senior Software Engineer?", "gold": [], "answer": "",
     "tags": ["acl", "unanswerable"], "user_groups": ["eng"]},
    {"q": "What is the company's parental leave policy?", "gold": [], "answer": "", "tags": ["unanswerable"]},
]


def distractors(n=180, seed=42):
    """Hard negatives: near-miss IDs (OPS-1424), same vocabulary on different topics
    (VPN outage in Tokyo, intern PTO), plus everyday chatter. Without these, a 20-doc corpus
    makes every retriever look perfect."""
    rng = random.Random(seed)
    systems = ["checkout", "search", "billing", "auth", "notifications", "inventory", "payments", "analytics"]
    topics = ["VPN", "laptop", "PTO", "deploy", "on-call", "expense", "SAML", "ETL", "latency", "wifi", "backup"]
    offices = ["Tokyo", "Berlin", "Austin", "Toronto", "Dublin"]
    people = ["ana", "omar", "kim", "dev.k", "priya.n", "lee.w", "chris", "tess", "jordan", "sam.t"]
    out = []
    for i in range(n):
        kind, sys_, top, off = i % 4, rng.choice(systems), rng.choice(topics), rng.choice(offices)
        if kind == 0:
            key = f"OPS-{rng.randint(1400, 1499)}" if rng.random() < 0.5 else f"IT-{rng.randint(800, 999)}"
            if key in ("OPS-1423", "IT-882"):
                key += "1"
            out.append({"source": "jira", "id": f"jira-noise-{i}", "key": key,
                        "summary": f"{sys_} {top} issue in {off}", "status": rng.choice(["Open", "Done", "Won't Do"]),
                        "reporter": rng.choice(people), "created": f"2025-{rng.randint(1, 11):02d}-{rng.randint(1, 28):02d}",
                        "url": f"https://jira.lumora.example/browse/{key}",
                        "description": f"Users in the {off} office report {top} problems on the {sys_} service. "
                                       f"p99 latency is {rng.randint(400, 3000)}ms during peak hours.",
                        "comments": [{"author": rng.choice(people),
                                      "body": f"Could not reproduce; the {sys_} dashboard looks normal. Moving to backlog."}]})
        elif kind == 1:
            out.append({"source": "slack", "id": f"slack-noise-{i}", "channel": rng.choice(["eng-general", "it-help", "random", "deploys"]),
                        "ts": f"2025-{rng.randint(1, 11):02d}-{rng.randint(1, 28):02d}",
                        "url": f"https://lumora.slack.example/archives/x/n{i}",
                        "messages": [{"user": rng.choice(people), "text": f"Is anyone else seeing {top} trouble with {sys_} from {off}?"},
                                     {"user": rng.choice(people), "text": f"Yeah, I think it's the {off} network again, restarting helped."}]})
        elif kind == 2:
            out.append({"source": "confluence", "id": f"conf-noise-{i}", "space": rng.choice(["IT", "ENG", "HR"]),
                        "title": f"{off} office: {top} notes", "author": rng.choice(people), "updated": "2023-06-01",
                        "url": f"https://wiki.lumora.example/x/{i}",
                        "body": f"This page collects {top} tips specific to the {off} office. "
                                f"Local contacts for {sys_} questions are listed in the office directory. "
                                f"This page is archived and may be out of date."})
        else:
            out.append({"source": "email", "id": f"email-noise-{i}", "from": f"{rng.choice(people)}@lumora.example",
                        "to": ["team@lumora.example"], "subject": f"{sys_} weekly update",
                        "date": f"2025-{rng.randint(1, 11):02d}-{rng.randint(1, 28):02d}",
                        "url": f"https://mail.lumora.example/msg/n{i}",
                        "body": f"This week the {sys_} team shipped {rng.randint(3, 15)} changes. "
                                f"Next week we focus on {top} improvements and the {off} launch."})
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "corpus.jsonl", "w") as f:
        for r in CORPUS + distractors():
            f.write(json.dumps(r) + "\n")
    with open(OUT / "qa.jsonl", "w") as f:
        for i, r in enumerate(QA):
            f.write(json.dumps({"id": f"q{i:02d}", **r}) + "\n")
    print(f"wrote {len(CORPUS)} gold-bearing docs + distractors and {len(QA)} questions to {OUT}")


if __name__ == "__main__":
    main()
