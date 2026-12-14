package analyze

import "strings"

var publicTokens = func() map[string]bool {
	tokens := make(map[string]bool)
	for _, token := range strings.Fields(`
		alias ar asa at awk basename bc bg c99 cal cat cd cflow chgrp chmod chown cksum cmp comm command
		compress continue cp crontab csplit ctags cut date dd df diff dirname du echo ed env ex exec exit
		expand export expr false fc fg file find fold fuser gencat getconf getopts grep hash head iconv id
		ipcrm ipcs jobs join kill lex link ln locale localedef logger logname lp ls m4 mailx make man mesg
		mkdir mkfifo more mv newgrp nice nl nohup od paste patch pathchk pax pr printf ps pwd read readonly
		renice rm rmdir sed sh sleep sort split strings strip stty tabs tail talk tee test time touch tput
		tr trap true tsort tty type ulimit umask unalias uname uncompress unexpand uniq unlink unset
		uudecode uuencode vi wait wc what who write xargs yacc zcat break
		base32 base64 basenc b2sum chcon chroot dir dircolors factor fmt groups install md5sum
		mktemp nproc numfmt pinky printenv ptx readlink realpath seq sha1sum sha224sum sha256sum sha384sum
		sha512sum shred shuf stat stdbuf sum tac timeout truncate users vdir whoami yes
		blkid column dmesg fallocate flock free getent hexdump hostname ip journalctl lsblk lscpu lsns
		mount namei nsenter partx pgrep pidof pkill prlimit pstree readprofile rev runuser setarch
		setpriv setsid ss su swapon switch_root systemctl taskset unshare uptime vmstat wall whereis
		-F -v -f -n -b --number --number-nonblank -u --utc --universal -q --quiet --silent --verbose
		-l -a -d -h -la -al --all -L -P --logical --physical --dereference --file-system
		-c -m -w --bytes --lines --decode -i --ignore-garbage
		zrok version curl wget bash ssh declare local typeset nameref let
		add apply archive branch build checkout clean clone commit config create delete describe
		diff disable enable export fetch format get help import init install list log merge move
		open pull push read rebase reflog remove rename replace reset restore revert run save
		server set show start status stop switch tag update update-ref upload write
		git sudo zsh fish dash python python3 ruby php
		-- -s -qO- --connect-timeout --max-time
	`) {
		tokens[token] = true
	}
	return tokens
}()

func PublicToken(token string) bool { return publicTokens[token] }
