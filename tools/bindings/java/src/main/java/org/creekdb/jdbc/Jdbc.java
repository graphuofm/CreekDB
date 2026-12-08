package org.creekdb.jdbc;

import java.lang.reflect.InvocationHandler;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.lang.reflect.Proxy;
import java.sql.ResultSet;
import java.sql.SQLException;
import java.sql.SQLFeatureNotSupportedException;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import org.creekdb.CreekdbException;

/**
 * The java.sql interfaces have hundreds of methods, most of which have no meaning here. A proxy
 * forwards each call to the method with the same signature on a small implementation class; calls it
 * does not have throw SQLFeatureNotSupportedException, and database failures become SQLException.
 */
final class Jdbc {
    private Jdbc() {}

    private static final Map<Method, Method> RESOLVED = new ConcurrentHashMap<>();
    private static final Method MISSING;

    static {
        try {
            MISSING = Object.class.getMethod("notify");
        } catch (NoSuchMethodException e) {
            throw new ExceptionInInitializerError(e);
        }
    }

    @SuppressWarnings("unchecked")
    static <T> T proxy(Class<T> iface, Object target) {
        InvocationHandler handler = (proxy, method, args) -> dispatch(iface, target, proxy, method, args);
        return (T) Proxy.newProxyInstance(iface.getClassLoader(), new Class<?>[] {iface}, handler);
    }

    private static Method resolve(Object target, Method method) {
        return RESOLVED.computeIfAbsent(method, m -> {
            try {
                Method found = target.getClass().getMethod(m.getName(), m.getParameterTypes());
                found.setAccessible(true);
                return found;
            } catch (NoSuchMethodException e) {
                return MISSING;
            }
        });
    }

    private static Object dispatch(Class<?> iface, Object target, Object proxy, Method method, Object[] args)
            throws Throwable {
        String name = method.getName();
        if (method.getDeclaringClass() == Object.class) {
            if (name.equals("equals")) {
                return proxy == args[0];
            }
            return method.invoke(target, args);
        }
        if (name.equals("isWrapperFor")) {
            return ((Class<?>) args[0]).isInstance(target);
        }
        if (name.equals("unwrap")) {
            if (((Class<?>) args[0]).isInstance(target)) {
                return target;
            }
            throw new SQLException("not a wrapper for " + args[0]);
        }
        // ResultSet.getXxx("column") is getXxx(columnIndex).
        if (iface == ResultSet.class && name.startsWith("get") && args != null && args.length > 0
                && method.getParameterTypes()[0] == String.class) {
            Class<?>[] types = method.getParameterTypes().clone();
            types[0] = int.class;
            Object[] byIndex = args.clone();
            byIndex[0] = ((CreekdbJdbcResultSet) target).findColumn((String) args[0]);
            return dispatch(iface, target, proxy, ResultSet.class.getMethod(name, types), byIndex);
        }
        Method implementation = resolve(target, method);
        if (implementation == MISSING) {
            if (method.isDefault()) {
                return InvocationHandler.invokeDefault(proxy, method, args);
            }
            throw new SQLFeatureNotSupportedException(iface.getSimpleName() + "." + name + " is not supported");
        }
        try {
            return implementation.invoke(target, args);
        } catch (InvocationTargetException e) {
            Throwable cause = e.getCause();
            if (cause instanceof CreekdbException || cause instanceof ArithmeticException
                    || cause instanceof NumberFormatException) {
                throw new SQLException(cause.getMessage(), cause);
            }
            throw cause;
        }
    }
}
