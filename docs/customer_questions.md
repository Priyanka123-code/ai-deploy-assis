# Questions to ask the customer before deployment

## Scope
- What must be protected: how many VMs, physical servers, databases?
- Total data size, daily change rate, expected yearly growth?
- What is out of scope?

## Recovery goals
- How much data loss is acceptable (RPO)?
- How quickly must systems return (RTO)?
- How long must backups be kept? How long must they be immutable?

## Environment
- VMware or Hyper-V, and which versions?
- Which Windows and Linux versions are available?
- Physical or virtual backup server and repository?
- Storage type and usable capacity for backups?

## Network
- IP plan, DNS, time server?
- Firewalls between components, and who opens ports?
- Link speed between source and repository? More than one site?

## Access and security
- Which accounts will be provided, with what rights?
- Domain or workgroup? MFA rules?
- Who may approve changes on production systems?

## Operations
- Backup window and maintenance window?
- Licence edition and quantity?
- Email alerts: server and recipients?

## Acceptance
- Which tests must pass for sign-off, and who signs?
- Which documents are expected, in what format?
