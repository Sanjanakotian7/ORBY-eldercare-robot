#!/bin/bash
# Make ORBY start automatically at boot, replacing the old server.py entry.
# Undo with:  crontab ~/orby/crontab.backup
cd "$(dirname "$0")"
crontab -l > crontab.backup 2>/dev/null
( crontab -l 2>/dev/null | grep -v "server.py" | grep -v "orby/run.sh"
  echo "@reboot sleep 10 && $PWD/run.sh > $PWD/orby.log 2>&1" ) | crontab -
echo "Boot entry is now:"; crontab -l
