# Ansible: runtime configuration of the containers

Run on the server where `docker compose up -d` is running (needs `ansible` and the
`community.docker` collection, and the user must be in the `docker` group).

```bash
cd ansible
ansible containers -i inventory.ini -m raw -a "echo connected"
ansible-playbook -i inventory.ini install_monitoring.yml   # 1st run: changed=1 per container
ansible-playbook -i inventory.ini install_monitoring.yml   # 2nd run: changed=0 (idempotent)
```

The containers have no Python, so the playbook uses the `raw` module with an explicit
"is it installed?" check. Packages installed this way are runtime changes: they are lost when a
container is recreated (for example by `docker compose up --build`), and the playbook can be run again.