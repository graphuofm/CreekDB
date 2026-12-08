/* The conda build of PostgreSQL was configured against an old glibc that still had <xlocale.h>
 * (pg_config.h sets HAVE_XLOCALE_H). glibc 2.26 removed it; locale_t now comes from <locale.h>. */
#include <locale.h>
