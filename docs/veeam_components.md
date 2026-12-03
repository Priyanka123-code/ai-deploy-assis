# Veeam components (Veeam Backup & Replication 13)

Checked 27 Nov 2026. "Official" = Veeam Help Center. "Third party" = confirm on Veeam's pages before relying on it.

| Component | What it does | Source status |
|---|---|---|
| Backup server | Runs Veeam; coordinates backup and restore jobs and resources | Official [1] |
| Backup proxy | Reads data from the source, processes it, sends it to the repository | Official [1] |
| Backup repository | Stores backup files and metadata | Official [1] |
| Gateway server | Bridges the backup server and certain repositories (shared folder, some deduplication appliances, object storage) | Official [2] |
| Data Mover | Service on components such as proxy and repository that does the data processing and transfer | Third party [5] |
| Mount server | Mounts a backup so files or application items can be restored | Third party [5] |
| Backup job | Defines what is backed up, where and when; each VM disk is handled as a task | Third party [5] |
| Hardened (immutable) repository | Linux repository where backup files cannot be changed or deleted during the immutability period | Official [3][4] |

## How they connect

    Backup server  (controls everything, runs the job)
          |
    Source host/VM --> Backup proxy --> Repository (Windows or hardened Linux)
                                          ^
                      Gateway server, only for repository types that need it

The backup server sends instructions. Backup data travels from source to repository.
In a small setup, one machine can hold more than one role.

## Hardened repository points (official [3][4])
- Linux server with block storage. NFS and SMB shares are not allowed.
- File system must support immutable files; XFS is recommended.
- Use forward incremental backup with active or synthetic full backups.
- The transport service runs as a non-root user; a separate immutability service sets the flags.

## Sources
1. https://helpcenter.veeam.com/docs/vbr/qsg/infrastructure_components.html?ver=13
2. https://helpcenter.veeam.com/docs/vbr/userguide/gateway_server.html?ver=13
3. https://helpcenter.veeam.com/docs/vbr/userguide/hardened_repository_limitations.html
4. https://helpcenter.veeam.com/docs/vbr/userguide/hardened_repository_immutability.html
5. https://www.samuraj-cz.com/en/article/veeam-backup-replication-components-architecture-and-topology/ (third party)
