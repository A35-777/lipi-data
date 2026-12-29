"""Run after provisioning E5. No network access is required."""
from lipi_data import Retriever

r=Retriever()
r.add_records([
    {"Item":"PX-11","City":"Surat","Net amount":"₹850"},
    {"Item":"PX-12","City":"Surat","Net amount":"N/A"},
    {"Item":"PX-13","City":"Pune","Net amount":"₹670"},
],"sales")
a=r.ask("PX-11 का नेट अमाउंट कितना है?",answer_language="hi")
assert a.direct_answer=="₹850" and a.verified
print(a.summary)
b=r.ask("sum net amount where city = Surat")
assert b.status=="partial_data" and b.calculation["excluded"]==1
print(b.summary, b.verification)
assert r.ask("PX-99 price").status=="entity_not_found"
r.close()
