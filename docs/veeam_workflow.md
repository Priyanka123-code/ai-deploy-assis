# Veeam deployment workflow

Scope: Windows backup server, backup proxy, Linux immutable repository, backup jobs, restore test.
Version direction: Veeam Backup & Replication 13. Record the exact build before use.
The lifecycle below is a general engineering practice, not an official Veeam procedure.

## Lifecycle

| Stage | Engineer does | Output | Gate to continue |
|---|---|---|---|
| 1. Requirements | Read SOW, ask open questions | Agreed scope | Customer confirms scope |
| 2. Design | Place server, proxy, repository; plan retention | Design note | Design reviewed |
| 3. Prerequisites | Check hardware, OS, accounts, DNS, time, ports, storage | Checklist with results | No unresolved failures |
| 4. Install | Install backup server and console | Working console | Services running |
| 5. Configure | Add virtual infrastructure, proxy, repository; set immutability | Configured infrastructure | Components show healthy |
| 6. Jobs | Create backup jobs, schedule, retention | Jobs | First run succeeds |
| 7. Verify | Restore test, immutability check | Evidence | Restore works |
| 8. UAT | Run test cases with customer | Signed UAT | Customer sign-off |
| 9. Handover | Write deployment report | Report, pending items | Accepted |

The order of steps 4 to 6 (install, add hosts, proxy, repository) follows the Veeam Quick Start Guide.

## Dependencies
- Backup server before anything else is added to it.
- Virtual infrastructure added before backing up its VMs.
- Linux server prepared (disk, file system, account) before adding it as a repository.
- Repository and proxy before the backup job.
- A successful backup before a restore test.

## SOW to activity mapping (sample SOW from the project notes, not a real customer)

| SOW line | Activities | Verification |
|---|---|---|
| Install Veeam Backup & Replication | Check requirements, install | Console opens, services run |
| Configure the backup server | Accounts, settings, add vSphere or Hyper-V | Hosts listed |
| Configure backup proxy | Assign proxy role, choose transport mode | Proxy available |
| Configure Linux backup repository | Prepare disk and account, add repository | Repository shows capacity |
| Configure repository immutability | Set immutability period | Setting confirmed; delete attempt is refused (lab only) |
| Configure backup jobs | Select VMs, schedule, retention | Job succeeds |
| Perform backup and restore testing | Back up, restore, record | Restored data is correct |

## Initial requirements

| Area | Requirement | Status |
|---|---|---|
| Backup server OS | 64-bit Windows; see Veeam's list for the exact versions | Verify for chosen build |
| Backup server CPU, RAM, disk (Windows) | Not recorded | PENDING: official page content could not be retrieved |
| Repository | Linux, block storage, file system supporting immutability | Verified, see veeam_components.md |
| Network ports | Take from Veeam's Used Ports page | PENDING |
| Platform compatibility | Check hypervisor version against Veeam's list | PENDING |

## Assumptions (change if the customer says otherwise)
- One site, virtual machines on VMware vSphere or Hyper-V (not yet chosen).
- Backup server on Windows, repository on a manually built Linux server.
- No tape, cloud copy or replication.
- Licensing is provided by the customer.

## Documentation to produce
Design note, prerequisite results, installation record, configuration record, UAT sheet, deployment report.

## Official starting points
- https://helpcenter.veeam.com/docs/vbr/qsg/infrastructure_components.html?ver=13
- https://helpcenter.veeam.com/docs/vbr/userguide/system_requirements_backup_server.html?ver=13
- https://helpcenter.veeam.com/docs/vbr/userguide/used_ports.html
